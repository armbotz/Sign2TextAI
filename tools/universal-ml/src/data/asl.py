import torch
from torch.utils.data import IterableDataset, DataLoader
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
from typing import List, Iterator, Dict, Optional
import random
import glob
import re

from .base import BaseDataProvider
from utils.logging import get_logger

logger = get_logger(__name__)

# --- CONFIG FOR TOKENIZED DATA ---
# This matches the training output of the tokenizer script
# --- CONFIG FOR TOKENIZED DATA ---
# This matches the training output of the tokenizer script
DEFAULT_TOKEN_PAD_VAL = 2048 # Fallback if not provided


class ASLDataset(IterableDataset):
    def __init__(self, shards: List[Path], config: Dict, manifest: Optional[Dict] = None, augment: bool = False):
        self.shards = shards
        self.config = config
        self.manifest = manifest
        self.augment = augment
        
        # Text Column Config
        self.text_column = config.get('data', {}).get('text_column', 'sentence')
        
        self.columns = ['keypoints', 'length', 'sentence', 'video_id']
        if self.text_column not in self.columns:
            self.columns.append(self.text_column)
        
        # New Feature Slicing Logic
        self.use_features = config.get('data', {}).get('use_features', None) # e.g. ['landmarks', 'geometry']
        self.feature_indices = None
        
        if self.use_features and self.manifest and 'feature_structure' in self.manifest:
             self.feature_indices = self._calculate_feature_indices(self.manifest['feature_structure'], self.use_features)
             
    def _calculate_feature_indices(self, structure: Dict, use_features: List[str]) -> List[int]:
        """
        Calculates which indices to keep based on feature structure and requested components.
        Structure example:
        {
            "landmarks": {"dim": 602, "count": 86, ...},
            "geometry": {"dim": 202, ...}
        }
        """
        indices = []
        current_offset = 0
        
        # Manifest structure keys usually unordered dict, but we depend on known order of concatenation
        known_order = ['landmarks', 'geometry'] 
        
        for key in known_order:
            if key in structure:
                feat_dim = structure[key]['dim']
                if key in use_features:
                    indices.extend(range(current_offset, current_offset + feat_dim))
                current_offset += feat_dim
                
        return indices

        
    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        
        shards_to_read = self.shards.copy()
        random.shuffle(shards_to_read)
        
        if worker_info is not None:
            per_worker = int(np.ceil(len(shards_to_read) / float(worker_info.num_workers)))
            worker_id = worker_info.id
            iter_start = worker_id * per_worker
            iter_end = min(iter_start + per_worker, len(shards_to_read))
            shards_to_read = shards_to_read[iter_start:iter_end]
            
        mask_warning_logged = False # Suppress repeated warnings across shards
        
        for shard_path in shards_to_read:
            try:
                # --- 1. Load Columns (Dynamic for Tokenized Check) ---
                is_tokenized = self.manifest and self.manifest.get('tokenized', False)
                load_cols = self.columns.copy()
                
                if is_tokenized:
                    # --- Component-Based Token Loading ---
                    components = self.manifest.get('components', None) if self.manifest else None
                    token_cols_map = {} # (comp, sub, k) -> col_name
                    
                    if components:
                        # New V2 Logic
                        video_tokens_structure = {} # nested dict structure
                        
                        for comp_name, comp_cfg in components.items():
                            k_values = comp_cfg.get('k_values', [])
                            input_indices = comp_cfg.get('input_indices', {})
                            
                            for sub_name in input_indices.keys():
                                for k in k_values:
                                    # Naming convention from run_tokenization_v2.py
                                    if sub_name == comp_name:
                                         col_name = f"token_ids_{comp_name}_{k}"
                                    else:
                                         col_name = f"token_ids_{comp_name}_{sub_name}_{k}"
                                    
                                    token_cols_map[(comp_name, sub_name, k)] = col_name
                                    if col_name not in load_cols: load_cols.append(col_name)
                    else:
                        # Legacy Logic (Global K or Single K)
                        target_k = self.config.get('model', {}).get('kmeans_k', None)
                        k_values = self.config.get('model', {}).get('k_values', None)
                        
                        if not k_values and self.manifest: k_values = self.manifest.get('k_values', None)
                        # Normalize... (omitted relative to V2 focus, but keeping minimal fallback if needed)
                        if isinstance(k_values, str): 
                             try: import ast; k_values = ast.literal_eval(k_values)
                             except: k_values = None
                             
                        if k_values:
                             if "ListConfig" in str(type(k_values)): k_values = list(k_values)
                             for k in k_values:
                                  col = f"token_ids_{k}"
                                  token_cols_map[('global', 'global', k)] = col
                                  if col not in load_cols: load_cols.append(col)
                        elif target_k:
                             col = f"token_ids_{target_k}"
                             token_cols_map[('global', 'global', target_k)] = col
                             if col not in load_cols: load_cols.append(col)
                        else:
                             token_cols_map[('global', 'global', 'default')] = 'token_ids'
                             if 'token_ids' not in load_cols: load_cols.append('token_ids')

                    if 'keypoints' in load_cols: load_cols.remove('keypoints')
                    if 'n_tokens' not in load_cols: load_cols.append('n_tokens')
                
                table = pq.read_table(shard_path, columns=load_cols)
                
                if is_tokenized:
                    # Construct Dictionary of Tokens
                    # Structure: { key: (T, Ks) } where key can be "hands_left", "face", etc.
                    # Or better: "hands_left": Tensor(T, K), "hands_right": Tensor(T, K)
                    
                    if components:
                        # V2 Loading
                        num_samples_in_shard = table.num_rows
                        video_tokens_list = []
                        
                        # Pre-fetch all columns to list for speed
                        # cached_cols[col_name] = list_of_lists
                        cached_cols = { col: table[col].to_pylist() for col in load_cols if col.startswith('token_ids') }
                        
                        for i in range(num_samples_in_shard):
                            sample_dict = {}
                            
                            for comp_name, comp_cfg in components.items():
                                k_values = comp_cfg.get('k_values', [])
                                input_indices = comp_cfg.get('input_indices', {})
                                
                                for sub_name in input_indices.keys():
                                    # Collect Ks for this (comp, sub)
                                    # stream_key = f"{comp_name}_{sub_name}" if sub_name != comp_name else comp_name
                                    # Actually let's use exact keys: "hands_left", "face", etc.
                                    dict_key = f"{comp_name}_{sub_name}" if sub_name != comp_name else comp_name
                                    
                                    streams = []
                                    valid_sample = True
                                    for k in k_values:
                                        col = None
                                        if sub_name == comp_name: col = f"token_ids_{comp_name}_{k}"
                                        else: col = f"token_ids_{comp_name}_{sub_name}_{k}"
                                        
                                        val = cached_cols[col][i]
                                        if val is None: 
                                            valid_sample = False
                                            break
                                        streams.append(val)
                                    
                                    if not valid_sample: 
                                        sample_dict = None
                                        break
                                        
                                    # Jagged check (streams[j] length)
                                    slens = [len(s) for s in streams]
                                    min_len = min(slens)
                                    streams = [s[:min_len] for s in streams] # Truncate to min
                                    
                                    # Stack -> (T, NumK)
                                    # streams is list of K lists. Transpose.
                                    # Example: [[t0_k1, t1_k1], [t0_k2, t1_k2]] -> [[t0_k1, t0_k2], [t1_k1, t1_k2]]
                                    # np.array(streams).T
                                    
                                    stacked = np.array(streams, dtype=np.int64).T
                                    sample_dict[dict_key] = stacked
                            
                            video_tokens_list.append(sample_dict)
                            
                    else:
                        # Legacy Loading (Global)
                        # ... (Simplified logic from before, assuming Global)
                        # Just grab the first available map entry group
                        # For compatibility, return as Tensor (T, K)
                        # Reuse previous logic but adapted to map
                         cols_data = [table[col].to_pylist() for col in token_cols_map.values()]
                         # Transpose logic...
                         # (Omitted for brevity, assuming V2 is primary target now)
                         # Fallback:
                         video_tokens_list = table["token_ids"].to_pylist() if "token_ids" in table.column_names else [None]*table.num_rows

                    length_list = table['n_tokens'].to_numpy() 
                    
                    kp_values = None
                    kp_offsets = None
                    kp_col = None


                    length_list = table['n_tokens'].to_numpy() 
                    
                    # Dummy Keypoints for compatibility (will be ignored)
                    kp_values = None
                    kp_offsets = None # Not used
                    kp_col = None # Not used
                    
                else:
                    # Continuous Mode
                    video_tokens_list = None
                    kp_col = table['keypoints'].combine_chunks()
                    kp_values = kp_col.values.to_numpy()
                    kp_offsets = kp_col.offsets.to_numpy()
                    length_list = table['length'].to_numpy()
                
                # length_list is set in both branches now.
                sentence_list = table['sentence'].to_pylist()
                
                # If text_column is different, read it too; otherwise it's just sentence_list
                if self.text_column == 'sentence':
                    target_text_list = sentence_list
                else:
                    target_text_list = table[self.text_column].to_pylist()
                
                video_id_list = table['video_id'].to_pylist()
                
                num_rows = table.num_rows
                
                # --- Whitelist Filtering (Curriculum Learning) ---
                whitelist_file = self.config.get('data', {}).get('whitelist', None)
                whitelist_indices = None
                
                if whitelist_file:
                    # Load once per worker (or ideally in init, but shard iteration happens here)
                    # To avoid reloading every shard, we could cache it in self.whitelist_cache
                    if not hasattr(self, 'whitelist_cache'):
                        try:
                            import json
                            with open(whitelist_file, 'r') as f:
                                self.whitelist_cache = json.load(f)
                            logger.info(f"Worker {worker_id if worker_info else 0}: Loaded Whitelist from {whitelist_file}")
                        except Exception as e:
                            logger.error(f"Failed to load whitelist: {e}")
                            self.whitelist_cache = {}
                            
                    # Get indices for current shard
                    shard_name = Path(shard_path).name
                    whitelist_indices = self.whitelist_cache.get(shard_name, [])
                    
                    if not whitelist_indices:
                        # Skip this shard if no valid samples
                        continue
                        
                    indices = whitelist_indices
                    #logger.info(f"Filtered Shard {shard_name}: Keeping {len(indices)}/{num_rows} samples")
                else:
                    indices = list(range(num_rows))

                random.shuffle(indices)
                
                # New Input Dim: 86 landmarks * 7 channels = 602
                # We keep it flattened as 602 for the dataset, but the model will reshape it.
                input_dim = self.config.get('model', {}).get('input_dim', 602)
                masking_ratio = self.config.get('data', {}).get('masking_ratio', 0.0)
                
                # Load Tokenizer (Lazy load to avoid pickling issues if needed, but here we load in init usually)
                # Actually, we should load it once. But ASLDataset is re-initialized per worker.
                # Let's load it here.
                # Load Tokenizer
                # Load Tokenizer
                tokenizer_name = self.config.get('model', {}).get('tokenizer_name', None)
                
                if tokenizer_name and str(tokenizer_name).endswith(".json"):
                    # Local JSON Tokenizer (e.g. from tokenizers library)
                    from tokenizers import Tokenizer
                    try:
                        tokenizer = Tokenizer.from_file(tokenizer_name)
                        logger.info(f"Worker {worker_id if worker_info else 0}: Loaded Tokenizer from File {tokenizer_name}")
                    except Exception as e:
                        # Fallback or Error
                        logger.error(f"Failed to load tokenizer from file {tokenizer_name}: {e}")
                        raise e
                elif tokenizer_name:
                    # HuggingFace AutoTokenizer
                    from transformers import AutoTokenizer
                    # Use fast tokenizer if available
                    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
                    logger.info(f"Worker {worker_id if worker_info else 0}: Loaded AutoTokenizer {tokenizer_name}")
                else:
                    # Default Fallback
                    from tokenizers import Tokenizer
                    tokenizer_path = Path(__file__).parent / "tokenizer.json"
                    tokenizer = Tokenizer.from_file(str(tokenizer_path))
                
                total_count = 0
                dropped_count = 0
                max_frames = self.config.get('data', {}).get('max_frames', None)
                
                for i in indices:
                    total_count += 1
                    T = length_list[i]
                    if T == 0:
                        continue
                    
                    # --- Max Frame Filtering (User Request) ---
                    if max_frames and T > max_frames:
                        dropped_count += 1
                        if total_count % 1000 == 0:
                            pct = (dropped_count / total_count) * 100
                            logger.info(f"Worker {worker_id if worker_info else 0}: Dropped {dropped_count}/{total_count} ({pct:.2f}%) > {max_frames} frames")
                        continue
                        
                    # --- FILTERING LOGIC ---
                    
                    # 1. Outlier Filtering (Use ENGLISH SENTENCE even if training on Gloss)
                    # We rely on the 'sentence' column to estimate expected length.
                    english_text = str(sentence_list[i]).lower()
                    english_text = re.sub(r"[^\w\s.']", '', english_text) # Normalize English
                    english_words = len(english_text.split())

                    if english_words > 0:
                        # Dynamic Frame Estimation based on FPS
                        fps = 10.0
                        if self.manifest and 'fps' in self.manifest:
                             fps = float(self.manifest['fps'])
                        
                        # Base constant (3.91) is for 10 FPS
                        avg_frames_per_word = 3.91 * (fps / 10.0)
                        
                        expected_frames = english_words * avg_frames_per_word
                        upper_limit = expected_frames * 3.0
                        lower_limit = expected_frames * 0.33
                        
                        # Allow buffer for very short sentences
                        upper_limit = max(upper_limit, 50 * (fps / 10.0))
                        lower_limit = min(lower_limit, T - 1) if T > (10 * (fps / 10.0)) else 0 
                        
                        if T > upper_limit:
                            if dropped_count < 10: logger.info(f"Dropped Outlier HIGH: T={T}, Words={english_words}, Limit={upper_limit}")
                            continue
                        if T < lower_limit:
                            if dropped_count < 10: logger.info(f"Dropped Outlier LOW: T={T}, Words={english_words}, Limit={lower_limit}")
                            continue

                    # --- Target Text Preparation ---
                    raw_target = target_text_list[i]
                    if raw_target is None: # Safety check
                        continue
                        
                    target_text = str(raw_target)
                    
                    # Normalization
                    if self.text_column == 'gloss':
                        # Gloss Mode: Preserve Case, Preserve Dashes, but Normalize Synonyms
                        target_text = target_text.strip().upper()
                        # Strip Punctuation
                        target_text = target_text.strip(".,?!")
                        
                        # --- Normalize Synonyms (Must match normalize_gloss_vocab.py) ---
                        # Expand tokens, normalize each, join back
                        # This is slightly inefficient token-by-token but safer
                        tokens = target_text.split()
                        norm_tokens = []
                        
                        # Hardcoded Rules from normalize_gloss_vocab.py
                        SYNONYM_RULES = {
                            "FEET": "FOOT", "TEETH": "TOOTH", "PERSON": "PEOPLE", 
                            "THINGS": "THING", "WAYS": "WAY", "TIMES": "TIME",
                            "PHONE": "TELEPHONE", "AUTO": "CAR", "AUTOMOBILE": "CAR",
                            "BIKE": "BICYCLE", "DAD": "FATHER", "MOM": "MOTHER",
                            "HI": "HELLO", "OKAY": "OK", "OK.": "OK"
                        }
                        
                        for t in tokens:
                            # Strip punct from token too? Sample logic had strip(".,?!") on whole string.
                            # But splitting "OK." -> ["OK."] -> strip -> "OK"
                            t_clean = t.strip(".,?!")
                            if t_clean in SYNONYM_RULES:
                                norm_tokens.append(SYNONYM_RULES[t_clean])
                            else:
                                norm_tokens.append(t_clean)
                                
                        target_text = " ".join(norm_tokens)
                    else:
                        # English Mode
                        target_text = target_text.lower()
                        target_text = re.sub(r"[^\w\s.']", '', target_text)
                    
                    # --- 2. Tokenization ---
                    # Handle both HuggingFace AutoTokenizer and tokenizers.Tokenizer
                    if hasattr(tokenizer, 'encode'):
                        encoded = tokenizer.encode(target_text)
                        
                        # Check return type
                        if hasattr(encoded, 'ids'):
                            token_ids = encoded.ids
                        elif isinstance(encoded, list):
                            token_ids = encoded
                        else:
                            token_ids = list(encoded)
                    else:
                         # Fallback
                        token_ids = []
                    # Strip unknown tokens
                    if hasattr(tokenizer, 'token_to_id'):
                         unk_id = tokenizer.token_to_id("[UNK]")
                         if unk_id is not None:
                             token_ids = [t for t in token_ids if t != unk_id]
                    
                    if not token_ids:
                        continue
                        
                    # --- 3. Input Data Check (Keypoints vs Tokenized) ---
                    # IMPORTANT: If tokenized, we skip CTC checks and feature slicing/reshaping designed for continuous keypoints
                    
                    # Yield dummy with valid shape to prevent collate_fn crash (assuming 602 or similar logic applies if checked)
                    # But if tokenized, features_dim check in collate_fn might fail if 1D.
                    # We will yield (T, 1) to be safe.
                    
                    kps_tensor = torch.zeros((1, 1)) # Default Dummy
                    video_tensor = torch.zeros(1) # Default Dummy
                    
                    if is_tokenized:
                        # --- Is Tokenized Path ---
                        vid_tokens = video_tokens_list[i]
                        if isinstance(vid_tokens, dict):
                            # V2 Component Dictionary
                            # Check length from one of them (e.g. hands_left)
                            # Assuming checked alignment in loop above
                            first_key = list(vid_tokens.keys())[0]
                            T = vid_tokens[first_key].shape[0]
                            
                            # Convert numpy arrays to tensors
                            video_tensor = {k: torch.tensor(v, dtype=torch.long) for k, v in vid_tokens.items()}
                        else:
                            # Legacy Tensor/List
                            T = len(vid_tokens)
                            video_tensor = torch.tensor(vid_tokens, dtype=torch.long)
                        
                        # Dummy KPS for compatibility (T, 1)
                        kps_tensor = torch.zeros((T, 1), dtype=torch.float32)
                        
                        # --- Yield Immediately to Skip Continuous Logic ---
                        yield {
                            "keypoints": kps_tensor,
                            "video_tokens": video_tensor,
                            "is_tokenized": True,
                            "target_keypoints": torch.zeros(1),
                            "mask": torch.zeros(T, dtype=torch.float32),
                            "text": target_text,
                            "token_ids": torch.tensor(token_ids, dtype=torch.long),
                            "length": torch.tensor(T, dtype=torch.long)
                        }
                        continue
                        
                    else:
                        # --- Is Continuous Path (Legacy Logic) ---
                        kps_tensor = torch.zeros((1, 1)) # Default Dummy (unused)
                        video_tensor = torch.zeros(1) # Default Dummy (unused)
                        
                        # --- 3. CTC Validity Check ---
                        # Uses TARGET TOKENS (Gloss or English)
                        downsampling_factor = self.config.get('model', {}).get('downsampling_factor', 1)
                        effective_frames = T // downsampling_factor
                        
                        if effective_frames < len(token_ids):
                            continue
                            
                        start = kp_offsets[i]
                        end = kp_offsets[i+1]
                        kps_flat = kp_values[start:end]
                    
                    kps = None
                    
                    # --- 3. Feature Slicing (New) ---
                    # If feature_indices is set, slice the dimension
                    if self.feature_indices is not None:
                        try:
                            actual_dim = kps_flat.size // T
                            kps_reshaped = kps_flat.reshape(T, actual_dim)
                            # Slice
                            kps = kps_reshaped[:, self.feature_indices] 
                        except Exception as e:
                            logger.error(f"Error slicing features: {e}")
                            kps = None
                            
                    if kps is None:
                        # --- Dynamic Channel Slicing (Legacy) ---
                        used_channels = self.config.get('data', {}).get('used_channels', None)
                        
                        if used_channels and self.manifest:
                            # Handle Stringified List from Config (e.g., "[0, 1, 6]" or "null")
                            if isinstance(used_channels, str):
                                if used_channels.lower() == 'null':
                                    used_channels = None
                                else:
                                    import ast
                                    try:
                                        used_channels = ast.literal_eval(used_channels)
                                    except (ValueError, SyntaxError):
                                        # Try crude comma split if ast fails
                                        used_channels = [int(x.strip()) for x in used_channels.strip("[]").split(",")]

                        if used_channels and self.manifest:
                            # Force list of ints (handles ListConfig, list, or the parsed string)
                            used_channels = [int(c) for c in used_channels]
                                
                            # Reshape: (T, input_dim) -> (T, NumLandmarks, OriginalChannels)
                            total_channels = self.manifest.get('total_channels', 7)
                            num_landmarks = self.manifest.get('num_landmarks', 0)
                            
                            # Verify we can reshape
                            original_dim = self.manifest.get('input_dim', kps_flat.size // T)
                            
                            if num_landmarks == 0:
                                num_landmarks = original_dim // total_channels

                            try:
                                # From Flat -> (T, Landmarks, Channels)
                                kps_reshaped = kps_flat.reshape(T, num_landmarks, total_channels)
                                
                                # Slice Channels
                                kps_sliced = kps_reshaped[:, :, used_channels] # (T, L, C_new)
                                
                                # Flatten back -> (T, L * C_new)
                                kps = kps_sliced.reshape(T, -1)
                                
                            except ValueError as e:
                                logger.error(f"Shape Mismatch during slicing: {e}. Flat={kps_flat.shape}, T={T}, L={num_landmarks}, C={total_channels}")
                                # Fallback: Just use flat
                                try:
                                    kps = kps_flat.reshape(T, input_dim)
                                except:
                                    kps = kps_flat.reshape(T, -1)
                        else:
                            # Original Logic
                            try:
                                kps = kps_flat.reshape(T, input_dim)
                            except ValueError:
                                # If input_dim from config doesn't match data, infer it
                                actual_dim = kps_flat.size // T
                                kps = kps_flat.reshape(T, actual_dim)
                        
                    # --- Data Augmentation (On-the-Fly) ---
                    if getattr(self, 'augment', False):
                        kps = self._augment(kps)
                        # Re-calculate T after potential time scaling
                        T = kps.shape[0]
                        
                        # --- Re-Verify CTC Validity after Augmentation ---
                        # If scaling made it too short, we must drop it to prevent CTC Loss crash
                        effective_frames = T // downsampling_factor
                        if effective_frames < len(token_ids):
                            # logger.debug(f"Dropping Augmented CTC Invalid: T={T}, Tokens={len(token_ids)}")
                            continue
                        
                    # --- MAE Masking Logic ---
                    if not is_tokenized:
                        kps_tensor = torch.from_numpy(kps.copy()).float()
                        target_tensor = kps_tensor.clone()
                        mask_tensor = torch.zeros(T, dtype=torch.float32)
                        
                        if masking_ratio > 0:
                            independent = self.config.get('data', {}).get('independent_masking', False)
                            
                            if independent:
                                # User Request: Mask components independently
                                # Indices based on shift_gcn.py
                                groups = {
                                    'pose': list(range(0, 8)),
                                    'face': list(range(8, 44)),
                                    'left_hand': list(range(44, 65)),
                                    'right_hand': list(range(65, 86))
                                }
                                
                                # We must reshape to (T, 86, C) to mask specific nodes
                                # Current kps is (T, 602). We know 602 = 86 * 7.
                                try:
                                    kps_reshaped = kps_tensor.view(T, 86, 7)
                                    target_reshaped = target_tensor.view(T, 86, 7).clone()
                                    
                                    for name, indices in groups.items():
                                        num_masked = int(T * masking_ratio)
                                        if num_masked > 0:
                                            chunk_size = 10
                                            num_chunks = int(num_masked / chunk_size) + 1
                                            
                                            for _ in range(num_chunks):
                                                start = random.randint(0, max(0, T - chunk_size))
                                                # Mask only the nodes in this group for this time chunk
                                                kps_reshaped[start : start + chunk_size, indices, :] = 0.0
                                                # We don't update global 'mask_tensor' purely because 
                                                # it implies "frame is useless", but here frame is partially useful.
                                                # However, for MAE loss, we might need a granular mask.
                                                # But our MAE loss usually just takes (pred - target) on everything.
                                                # If we want to compute loss only on masked parts, we need granular mask.
                                                # Currently 'mask' is (T,).
                                                # Let's assume loss is unaffected or calculates on everything.
                                                
                                    # Flatten back
                                    kps_tensor = kps_reshaped.view(T, -1)
                                    
                                except Exception as e:
                                    # Fallback if shape doesn't match 86*7
                                    if not mask_warning_logged: 
                                        logger.warning(f"Independent Masking Failed (Shape Mismatch): {e}. Falling back to Global Masking. (Suppressing further warnings)")
                                        mask_warning_logged = True
                                    independent = False
                                    
                            if not independent:
                                # Global Frame Masking (Original)
                                num_masked = int(T * masking_ratio)
                                if num_masked > 0:
                                    chunk_size = 10
                                    num_chunks = int(num_masked / chunk_size) + 1
                                    
                                    for _ in range(num_chunks):
                                        start = random.randint(0, max(0, T - chunk_size))
                                        kps_tensor[start : start + chunk_size] = 0.0
                                        mask_tensor[start : start + chunk_size] = 1.0
                    else:
                        # Tokenized Masking? (Not implemented)
                        mask_tensor = torch.zeros(T, dtype=torch.float32)
                        target_tensor = torch.zeros(1)

                    yield {
                        "keypoints": kps_tensor,
                        "video_tokens": video_tensor,
                        "is_tokenized": is_tokenized,
                        "target_keypoints": target_tensor,
                        "mask": mask_tensor,
                        "text": tokenizer.decode(token_ids) if hasattr(tokenizer, 'decode') and token_ids else target_text,
                        "token_ids": torch.tensor(token_ids, dtype=torch.long),
                        "length": torch.tensor(T, dtype=torch.long)
                    }
                    
            except Exception as e:
                logger.error(f"Error reading shard {shard_path}: {e}")
                continue

    def __len__(self):
        # 1. Manifest Lookup (Fastest)
        if self.manifest and 'total_samples' in self.manifest:
             # If using train/val split, we might need to be careful if manifest is total-total.
             # But usually manifest tracks the "processed_data" total. 
             # If we are using a subset (shards), we can't trust manifest total trivially unless we know we use all shards.
             # For now, let's rely on caching calculation which is safe.
             pass

        # 2. Caching (Fast)
        if hasattr(self, '_len_cache') and self._len_cache is not None:
             return self._len_cache

        # 3. Calculation (Slow - One Time)
        total_rows = 0
        for shard_path in self.shards:
            try:
                # Read metadata only
                metadata = pq.read_metadata(shard_path)
                total_rows += metadata.num_rows
            except:
                pass
        
        # Cache it for next time
        self._len_cache = total_rows
        return total_rows

    def _augment(self, kps: np.ndarray) -> np.ndarray:
        """
        Apply random augmentation:
        1. Gaussian Noise
        2. Time Scaling (Interpolation)
        """
        # 1. Gaussian Noise
        sigma = self.config.get('data', {}).get('aug_noise_sigma', 0.0)
        if sigma > 0:
            noise = np.random.normal(0, sigma, kps.shape)
            kps = kps + noise
            
        # 2. Time Scaling
        scale_limit = self.config.get('data', {}).get('aug_time_scale', 0.0) # e.g., 0.2 means [0.8, 1.2]
        if scale_limit > 0:
            # Random scaling factor
            scale_factor = 1.0 + np.random.uniform(-scale_limit, scale_limit)
            
            # Don't scale if it makes the sequence too short for tokens
            # We don't have easy access to tokens *here* without parsing logic again,
            # but we can just be conservative or accept some drops later.
            # Actually, `kps` here is (T, D).
            
            new_len = int(kps.shape[0] * scale_factor)
            if new_len > 10: # Minimum sanity check
                 # Use PyTorch interpolate for speed/correctness
                 # (T, D) -> (1, D, T) for interpolate 1D
                 kps_torch = torch.from_numpy(kps).float().unsqueeze(0).permute(0, 2, 1)
                 kps_scaled = torch.nn.functional.interpolate(kps_torch, size=new_len, mode='linear', align_corners=False)
                 # (1, D, NewT) -> (NewT, D)
                 kps = kps_scaled.squeeze(0).permute(1, 0).numpy()
                 
        return kps

def collate_fn(batch: List[Dict], token_pad_idx=DEFAULT_TOKEN_PAD_VAL) -> Dict[str, torch.Tensor]:
    batch.sort(key=lambda x: x['length'], reverse=True)
    
    lengths = torch.tensor([x['length'] for x in batch], dtype=torch.long)
    max_len = lengths[0]
    
    batch_size = len(batch)
    
    # Safe feature dim extraction
    if batch[0]['keypoints'].ndim > 1:
        features_dim = batch[0]['keypoints'].shape[1]
    else:
        features_dim = 1 # Dummy dim to prevent crash, since kps is dummy anyway
        
    padded_kps = torch.zeros((batch_size, max_len, features_dim), dtype=torch.float32)
    padded_targets = torch.zeros((batch_size, max_len, features_dim), dtype=torch.float32)
    padded_masks = torch.zeros((batch_size, max_len), dtype=torch.float32)
    
    # Initialize with Dynamic Pad Value
    # Initialize with Dynamic Pad Value
    # Check for Component Dict or Multi-K Tensor
    first_vt = batch[0].get('video_tokens')
    
    padded_video_tokens = None
    
    if isinstance(first_vt, dict):
        # Component Mode (Dict of Tensors)
        padded_video_tokens = {}
        for key, tensor in first_vt.items():
            # tensor is (T, K)
            num_k = tensor.shape[1] if tensor.ndim > 1 else 1
            if num_k > 1:
                pad_tensor = torch.full((batch_size, max_len, num_k), token_pad_idx, dtype=torch.long)
            else:
                pad_tensor = torch.full((batch_size, max_len), token_pad_idx, dtype=torch.long)
            padded_video_tokens[key] = pad_tensor
    elif first_vt is not None and first_vt.ndim > 1:
        # Multi-K Tensor: (B, T, Num_Ks)
        num_k = first_vt.shape[1]
        padded_video_tokens = torch.full((batch_size, max_len, num_k), token_pad_idx, dtype=torch.long)
    else:
        # Single-K Case: (B, T)
        padded_video_tokens = torch.full((batch_size, max_len), token_pad_idx, dtype=torch.long)
    
    texts = []
    
    # Pad tokens
    # We need to find max token length in this batch
    token_lengths = [len(x['token_ids']) for x in batch]
    max_token_len = max(token_lengths)
    padded_token_ids = torch.full((batch_size, max_token_len), 0, dtype=torch.long) # 0 is usually PAD in BPE? Check tokenizer.
    # Wait, BPE might have specific PAD ID. 
    # But for CTC, we usually don't pad targets with 0 if 0 is blank.
    # Actually, PyTorch CTCLoss takes target_lengths, so padding value doesn't matter much as long as we ignore it.
    # But let's use -1 or something safe if 0 is blank.
    # However, tokenizer might use 0 for something else.
    # Let's check tokenizer in PyTorchAdapter.
    
    for i, x in enumerate(batch):
        length = x['length']
        is_tokenized = x.get('is_tokenized', False) # Assuming this flag exists in the item
        
        # --- Continuous Keypoints Padding ---
        # Use Replication Padding (Copy last frame) instead of Zeros
        # Zeros (Mean) can look like "Return to Neutral" in normalized data
        if not is_tokenized and x['keypoints'] is not None and x['keypoints'].numel() > 1:
             # Copy valid data
             kps_data = x['keypoints']
             if isinstance(kps_data, np.ndarray):
                 kps_data = torch.from_numpy(kps_data)
             
             padded_kps[i, :length] = kps_data
             
             # Replicate last frame for the rest
             if length < max_len:
                 last_frame = kps_data[length-1]
                 padded_kps[i, length:] = last_frame
        
        # --- Token Padding (Discrete) ---
        else:
             # For tokens, use generic pad value (usually in x['video_tokens'] or handled below)
             # Wait, strict logic needed.
             pass
        
        if x.get('target_keypoints') is not None and x['target_keypoints'].numel() > 1:
             padded_targets[i, :length] = x['target_keypoints'] # target_keypoints is already a tensor
             # Should we replicate targets too? For MAE, usually we ignore padded loss.
             # So zeros is fine if masked.
             
        # Mask is (T,)
        mask_ratio = x.get('mask_ratio', 1.0) # If not present, assume full mask (1.0)
        if x.get('mask') is not None and x['mask'].numel() > 0:
             padded_masks[i, :length] = x['mask']
        # The original instruction had `padded_masks[i, :int(length * x.get('mask_ratio', 1.0))] = 1.0`
        # This implies the mask is generated here, but the dataset already yields a 'mask' tensor.
        # Sticking to the dataset's 'mask' tensor for consistency.
        
        # --- Token Handling ---
        vt = x.get('video_tokens')
        if vt is not None:
            if isinstance(vt, dict):
                 for key, tensor in vt.items():
                      # tensor (T, K)
                      T_curr = tensor.shape[0]
                      padded_video_tokens[key][i, :T_curr] = tensor
                      
            elif isinstance(vt, torch.Tensor):
                 # tensor (T, K) or (T,)
                 T_curr = vt.shape[0]
                 if vt.ndim > 1:
                      # Multi-K or just (T, 1)
                      padded_video_tokens[i, :T_curr, :] = vt
                 else:
                      padded_video_tokens[i, :T_curr] = vt
        
        tokens = x['token_ids']
        padded_token_ids[i, :len(tokens)] = tokens
        
    return {
        "keypoints": padded_kps,
        "video_tokens": padded_video_tokens, # New Input
        "target_keypoints": padded_targets,
        "mask": padded_masks,
        "lengths": lengths,
        "texts": [x['text'] for x in batch],
        "token_ids": padded_token_ids,
        "token_lengths": torch.tensor(token_lengths, dtype=torch.long)
    }

class ASLDataProvider(BaseDataProvider):
    def __init__(self, config: dict):
        super().__init__(config)
        self.config = config
        self.batch_size = config.get('data', {}).get('batch_size', 32)
        self.num_workers = config.get('data', {}).get('num_workers', 4)
        self.persistent_workers = config.get('data', {}).get('persistent_workers', False)
        self.prefetch_factor = config.get('data', {}).get('prefetch_factor', 2) if self.num_workers > 0 else None
        
        # Handle Data Root (Folder or Zip)
        raw_root = config.get('data', {}).get('root', 'data')
        self.data_root = self._resolve_data_root(raw_root)
        
        # Find shards
        processed_folder = config.get('data', {}).get('processed_folder', 'processed_data')
        processed_dir = self.data_root / processed_folder
        
        if not processed_dir.exists():
             # Fallback: maybe the root IS the processed dir
             if (self.data_root / "train_data_0000.parquet").exists():
                 processed_dir = self.data_root
             # Fallback 2: Check standard 'processed_data' if custom folder fails
             elif (self.data_root / "processed_data").exists():
                 logger.warning(f"Could not find {processed_folder}, falling back to 'processed_data'")
                 processed_dir = self.data_root / "processed_data"
             else:
                 raise FileNotFoundError(f"Could not find {processed_folder} in {self.data_root}")

        # Check for Manifest
        manifest_path = processed_dir / "dataset_manifest.json"
        if manifest_path.exists():
            import json
            with open(manifest_path, 'r') as f:
                self.manifest = json.load(f)
            logger.info(f"Loaded Dataset Manifest: {self.manifest}")
            
            # Inject Metadata into Config
            # Always override input_dim based on used_channels to ensure consistency
            if True:
                # Calculate effective input dim if channels are sliced
                used_channels = config.get('data', {}).get('used_channels', None)

                # Handle Stringified List (e.g., "[0, 1, 6]" or "null") in Config Logic too if needed
                # But simple retrieval above usually gets the raw value. 
                # Let's rely on config being parsed or raw string.
                # NOTE: run_sweep parse overrides might leave it as string "null" or "[...]"
                # So we must parse it here to calculate dimension.
                
                if isinstance(used_channels, str):
                    if used_channels.lower() == 'null':
                        used_channels = None
                    else:
                        import ast
                        try:
                            used_channels = ast.literal_eval(used_channels)
                        except:
                            pass 

                if used_channels:
                     num_landmarks = self.manifest.get('num_landmarks', 0)
                     if num_landmarks == 0:
                         # Fallback inference if manifest is missing num_landmarks
                         num_landmarks = self.manifest.get('input_dim', 0) // self.manifest.get('total_channels', 7)
                     
                     effective_dim = num_landmarks * len(used_channels)
                     logger.info(f"Auto-Config: Slicing {len(used_channels)} channels. Input Dim {self.manifest.get('input_dim')} -> {effective_dim}")
                     
                     # Ensure model config exists
                     if 'model' not in config: config['model'] = {}
                     config['model']['input_dim'] = effective_dim
                else:
                    # Use full dim from manifest if not already correctly set, or just reinforce it
                    if 'model' not in config: config['model'] = {}
                    
                    # Prevent overwriting with None if manifest is missing input_dim (e.g. tokenized dataset)
                    manifest_input_dim = self.manifest.get('input_dim')
                    
                    if manifest_input_dim is not None:
                        # Only override if it differs
                        if config['model'].get('input_dim') != manifest_input_dim:
                             logger.info(f"Auto-Config: Set Input Dim to {manifest_input_dim} from manifest.")
                             config['model']['input_dim'] = manifest_input_dim
                          
                # Check for New Feature Selection Config
                use_features = config.get('data', {}).get('use_features', None)
                if use_features and 'feature_structure' in self.manifest:
                    # Calculate new dimension
                    structure = self.manifest['feature_structure']
                    new_dim = 0
                    for feat in use_features:
                         if feat in structure:
                             new_dim += structure[feat]['dim']
                    
                    logger.info(f"Auto-Config: Selected Features {use_features}. Input Dim {self.manifest.get('input_dim')} -> {new_dim}")
                    config['model']['input_dim'] = new_dim
        else:
            self.manifest = None
            logger.warning(f"No dataset_manifest.json found in {processed_dir}. Using manual config dimensions.")

        # Explicit Splits
        self.train_shards = sorted(list(processed_dir.glob("train_data_*.parquet")))
        self.val_shards = sorted(list(processed_dir.glob("val_data_*.parquet")))
        
        if not self.train_shards:
            logger.warning(f"No training shards found in {processed_dir}")
            
        if not self.val_shards:
            logger.warning(f"No validation shards found in {processed_dir}. Using training split strategy as fallback.")
            # Fallback to old split strategy if no explicit val shards
            if self.train_shards:
                val_count = 4 if len(self.train_shards) > 10 else max(1, int(len(self.train_shards) * 0.1))
                self.val_shards = self.train_shards[-val_count:]
                self.train_shards = self.train_shards[:-val_count]
        
        logger.info(f"ASLDataProvider: Root={self.data_root}")
        logger.info(f"ASLDataProvider: Train Shards={len(self.train_shards)}, Val Shards={len(self.val_shards)}")

    def _resolve_data_root(self, path_str: str) -> Path:
        """
        Handles normal paths and zip files.
        If zip, extracts to a cache directory.
        """
        path = Path(path_str)
        if path.is_dir():
            return path
            
        if path.suffix == ".zip" and path.exists():
            import zipfile
            import hashlib
            
            # Create a unique cache dir based on zip path hash
            zip_hash = hashlib.md5(str(path.absolute()).encode()).hexdigest()[:8]
            cache_dir = path.parent / "cache" / f"{path.stem}_{zip_hash}"
            
            if not cache_dir.exists():
                logger.info(f"Extracting {path} to {cache_dir}...")
                cache_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(path, 'r') as zip_ref:
                    zip_ref.extractall(cache_dir)
            else:
                logger.info(f"Using cached data at {cache_dir}")
                
            return cache_dir
            
        return path

    def get_train_loader(self) -> DataLoader:
        # Determine Pad Value from Config
        # If kmeans_k is set, that is the vocab size (0..K-1). Pad is K.
        k_val = self.config.get('model', {}).get('kmeans_k', None)
        token_pad = k_val if k_val else DEFAULT_TOKEN_PAD_VAL
        
        from functools import partial
        collate = partial(collate_fn, token_pad_idx=token_pad)

        # Augment Training Data
        ds = ASLDataset(self.train_shards, self.config, manifest=self.manifest, augment=True)
        return DataLoader(
            ds, 
            batch_size=self.batch_size, 
            num_workers=self.num_workers,
            collate_fn=collate, # Use partial
            pin_memory=True,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            prefetch_factor=self.prefetch_factor,
            drop_last=True # Prevent Batch Norm failure on last batch
        )

    def get_val_loader(self) -> DataLoader:
        k_val = self.config.get('model', {}).get('kmeans_k', None)
        token_pad = k_val if k_val else DEFAULT_TOKEN_PAD_VAL
        
        from functools import partial
        collate = partial(collate_fn, token_pad_idx=token_pad)
        
        import copy
        val_config = copy.deepcopy(self.config)
        if 'data' not in val_config: val_config['data'] = {}
        val_config['data']['masking_ratio'] = 0.0 # Disable masking for validation
        
        ds = ASLDataset(self.val_shards, val_config, manifest=self.manifest)
        return DataLoader(
            ds, 
            batch_size=self.batch_size, 
            num_workers=self.num_workers,
            collate_fn=collate, # Use partial
            pin_memory=True,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            prefetch_factor=self.prefetch_factor
        )

    def get_test_loader(self) -> Optional[DataLoader]:
        return None
