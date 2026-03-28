from typing import Dict, Any, List, Optional, Callable
import torch
import torch.nn as nn
from src.data.adapters.base import AbstractDataAdapter
from src.data.tokenizer import TokenizerWrapper
from src.core.registry import register

@register("adapters", "RuntimeDataAdapter")
class RuntimeDataAdapter(AbstractDataAdapter):
    """
    The logic layer that maps Data rows to Tensors, 
    applies the Normalizer, and Augmentations.
    
    task_mode controls tokenization:
      - "classification": skip tokenizer (uses class_id from metadata)
      - "seq2seq": run tokenizer on text (for sentence-level translation)
    """
    def __init__(
        self, 
        tokenizer: Optional[TokenizerWrapper] = None, 
        normalizer: Optional[Callable] = None, 
        augmentations: Optional[List[nn.Module]] = None, 
        text_augmentations: Optional[Any] = None,
        config: Optional[Dict[str, Any]] = None,
        task_mode: str = None,
        use_synonym_map: bool = False,
    ):
        """
        Inject dependencies and augmentation modules.
        normalizer: callable (e.g. PoseNormalizer) that takes (T,V,C) and returns (T,V,C).
        task_mode: "classification" or "seq2seq". If None, auto-detects.
        """
        super().__init__(config)
        self.tokenizer = tokenizer
        self.normalizer = normalizer
        self.augmentations = nn.ModuleList(augmentations) if augmentations else nn.ModuleList()
        self.text_augmentations = text_augmentations
        self.task_mode = task_mode or "classification"
        self.use_synonym_map = use_synonym_map
        self.synonym_id_map = {}
        
        if self.use_synonym_map:
            try:
                import json
                from pathlib import Path
                # Hardcoded resolution directory based on structural extraction default 
                vocab_path = Path("data/training_ready/asl_citizen_arrow/gloss_vocab.json")
                synonym_path = Path("src/data/synonyms.json")
                
                if vocab_path.exists() and synonym_path.exists():
                    with open(vocab_path, "r", encoding="utf-8") as f:
                        vocab = json.load(f) # {str: int} representing Label -> ID
                    with open(synonym_path, "r", encoding="utf-8") as f:
                        syn_map = json.load(f) # {str(Target): str(Base)}
                        
                    for target_str, base_str in syn_map.items():
                        if target_str in vocab and base_str in vocab:
                            target_id = vocab[target_str]
                            base_id = vocab[base_str]
                            self.synonym_id_map[target_id] = base_id
                            
                    print(f"[RuntimeDataAdapter] Loaded {len(self.synonym_id_map)} synonym overrides.")
            except Exception as e:
                print(f"[RuntimeDataAdapter] Failed to load synonyms map: {e}")

        # Feature dimension slicing setup
        self.slice_indices = None
        
        # Check if feature engineering is shifted to the model (GPU side)
        model_features_active = False
        if self.config:
            # Pydantic Config object access
            model_conf = getattr(self.config, "model", None)
            if model_conf and getattr(model_conf, "feature_engineering", []):
                model_features_active = True
                print("[RuntimeDataAdapter] Model-side GPU features detected. Reverting to raw landmark loading.")

        feature_configs = self.config.get("feature_engineering", []) if self.config else []
        if (feature_configs or model_features_active):
            try:
                import json
                from pathlib import Path
                arrow_dir = self.config.get("data", {}).get("arrow_output_dir", "data/training_ready/asl_citizen_arrow")
                metadata_path = Path(arrow_dir) / "features_metadata.json"
                
                if metadata_path.exists():
                    with open(metadata_path, 'r', encoding='utf-8') as f:
                        meta = json.load(f)
                    
                    layout = meta.get("channel_layout", {})
                    
                    # If GPU model features are active, we ONLY want the base channels (x,y,z,conf)
                    if model_features_active:
                        if "base" in layout:
                            start, end = layout["base"]
                            indices = list(range(start, end))
                            # Add confidence channel if it exists and isn't part of base
                            # (Typically 86-landmark layout has 7 channels, base is often [:3])
                            # In asl.py, it's [raw_3, vel_3, conf_1].
                            # Let's ensure we get the confidence too.
                            if "confidence" in layout:
                                c_start, c_end = layout["confidence"]
                                indices.extend(list(range(c_start, c_end)))
                            self.slice_indices = sorted(list(set(indices)))
                            print(f"[RuntimeDataAdapter] Slicing to raw indices: {self.slice_indices}")
                        return

                    # Standard CPU-side/Dataset-side feature loading logic
                    if "base" in layout:
                        start, end = layout["base"]
                        indices = list(range(start, end))
                    else:
                        indices = []
                        
                    for blk in feature_configs:
                        btype = blk.get("type")
                        if blk.get("is_dynamic", False) or btype in ["HandAnglesBlock", "PinchDistancesBlock", "EnergyFeatureBlock"]:
                            continue
                        if btype not in layout:
                            raise RuntimeError(f"Feature '{btype}' requires a dataset rebuild. Please set force_reprocess: true")
                        start, end = layout[btype]
                        indices.extend(list(range(start, end)))
                    
                    if len(indices) < meta.get("total_channels", 0):
                        self.slice_indices = sorted(list(set(indices)))
                        print(f"[RuntimeDataAdapter] Active features sliced to {len(self.slice_indices)} channels.")
            except RuntimeError as re:
                raise re
            except Exception as e:
                print(f"[RuntimeDataAdapter] Warning: Feature metadata parsing failed: {e}")

    def get_item(self, row: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        1. Extract text -> Tokenize (only in seq2seq mode).
        2. Extract keypoints -> Scale.
        3. Apply Geometric/Signal Augmentations.
        4. Return dict.
        """
        # 1. Handle Text
        text = row.get("text", "")
        
        # Only tokenize in seq2seq mode
        if self.task_mode == "seq2seq":
            if not hasattr(self, 'union_vocab'):
                try:
                    import json
                    from pathlib import Path
                    
                    config_vocab = self.config.get("vocab_path", "data/training_ready/union_gloss_vocab.json")
                    vocab_path = Path(config_vocab)
                    
                    if vocab_path.exists():
                        with open(vocab_path, "r", encoding="utf-8") as f:
                            self.union_vocab = json.load(f)
                    else:
                        # Silenced: The pipeline uses native sequence mapping intercepted by collate_fn
                        self.union_vocab = {}
                except Exception as e:
                    print(f"Failed loading seq2seq vocab: {e}")
                    self.union_vocab = {}

            # Map the ASL sequence ("APPLE BOOK OUTSIDE") to Token IDs
            words = text.split()
            token_ids = []
            for w in words:
                clean = w.strip().upper()
                if clean in self.union_vocab:
                    token_ids.append(self.union_vocab[clean])
                elif "<unk>" in self.union_vocab:
                    token_ids.append(self.union_vocab["<unk>"])
                    
            tokens_tensor = torch.tensor(token_ids, dtype=torch.long)
        else:
            tokens_tensor = torch.tensor([], dtype=torch.long)

        # 2. Handle Keypoints
        kp = row.get("keypoints")
        if not isinstance(kp, torch.Tensor):
            kp = torch.tensor(kp, dtype=torch.float32)
        else:
            kp = kp.to(torch.float32)

        # Apply dimension slicing from offline cache
        if getattr(self, "slice_indices", None) is not None:
            kp = kp[:, :, self.slice_indices]

        # Apply Normalization (centering + per-sample standardization)
        # Normalizer runs on CPU — cheap, deterministic, uses .clone() internally
        if self.normalizer:
            kp = self.normalizer(kp)

        # NOTE: Augmentations are applied on GPU in DeepLearningRunner._run_batch()
        # for batched (B,T,V,C) processing. They are NOT applied here anymore.

        # 4. Extract class_id for classification (from metadata)
        metadata = row.get("metadata", {})
        class_id = metadata.get("class_id", -1)
        
        # 4.5. Apply Synonym Remapping interception
        if self.use_synonym_map and class_id in self.synonym_id_map:
            class_id = self.synonym_id_map[class_id]

        return {
            "keypoints": kp,
            "tokens": tokens_tensor,
            "class_id": torch.tensor(class_id, dtype=torch.long),
            "text": text # Keep original text for debugging
        }
