import glob
import os
import logging
from typing import Dict, Any, Iterator, List, Optional
import pyarrow as pa
import torch
from src.core.block import Block
from src.core.registry import register
import numpy as np
import hashlib
from concurrent.futures import ProcessPoolExecutor

logger = logging.getLogger(__name__)


@register("blocks", "FileSourceBlock")
class FileSourceBlock(Block):
    """
    A concrete Data Cell that iterates over files matching a pattern. 
    Ensures deterministic order.
    """
    def __init__(self, config: Dict):
        super().__init__(config)
        self.path = config.get("path")
        self.glob_pattern = config.get("glob_pattern", "*")
        if not self.path:
            raise ValueError("FileSourceBlock requires 'path' in config")

    def process(self, data: Any = None) -> Iterator[Dict[str, Any]]:
        """
        Yields a dictionary {'path': str, 'metadata': dict} for each file found.
        """
        files = self._scan_directory(self.path, self.glob_pattern)
        for f in files:
            yield {"path": f, "metadata": {}}

    def _scan_directory(self, path: str, pattern: str) -> List[str]:
        """
        Helper to perform the glob scan. MUST sort the results to ensure determinism.
        """
        full_pattern = os.path.join(path, pattern)
        files = glob.glob(full_pattern, recursive=True)
        # Filter out directories
        files = [f for f in files if os.path.isfile(f)]
        return sorted(files)

@register("blocks", "LegacyV3SourceBlock")
class LegacyV3SourceBlock(Block):
    """
    Adapts existing V3 Arrow files to the V4 Block interface.
    """
    def __init__(self, config: Dict):
        super().__init__(config)
        self.arrow_path = config.get("arrow_path")
        if not self.arrow_path:
            raise ValueError("LegacyV3SourceBlock requires 'arrow_path' in config.")
        
        self.source = pa.memory_map(self.arrow_path)
        self.reader = pa.ipc.open_file(self.source)
        self.table = self.reader.read_all()

    def process(self, indices: List[int] = None) -> Iterator[Dict]:
        """
        Yields samples from V3 Arrow file, converting on the fly.
        """
        target_indices = indices if indices is not None else range(len(self.table))
        
        for i in target_indices:
            row_dict = self.table.slice(i, 1).to_pydict()
            kp_flat = row_dict['keypoints'][0]
            text = row_dict['text'][0]
            num_frames = row_dict.get('num_frames', [None])[0]
            
            kp = torch.tensor(kp_flat)
            if num_frames:
                kp = kp.view(num_frames, -1, 3)
            
            yield {
                "keypoints": kp,
                "text": text,
                "metadata": {k: v[0] for k, v in row_dict.items() if k not in ['keypoints', 'text']}
            }

    def __len__(self) -> int:
        return len(self.table)

    def close(self):
        if hasattr(self, 'source') and self.source:
            self.source.close()
            self.source = None

@register("blocks", "ArrowSourceBlock")
class ArrowSourceBlock(Block):
    """
    Reads from an Apache Arrow file (Memory Mapped).
    Supports filtering by 'split' column.
    Picklable for multi-worker DataLoader (re-opens file in each worker).
    
    Optimized for performance:
    - Pre-caches text/class_id/shapes at init for O(1) access
    - Uses numpy for keypoint extraction (avoids Python list overhead)
    - Exposes `lengths` for BucketSampler
    """
    def __init__(self, config: Dict):
        super().__init__(config)
        self.arrow_path = config.get("arrow_path")
        if not self.arrow_path:
            raise ValueError("ArrowSourceBlock requires 'arrow_path' in config.")
        
        self.split = config.get("split")
        self._open_file()

    def _open_file(self):
        """Open the Arrow file, read table, and setup column references without Python caching."""
        self.source = pa.memory_map(self.arrow_path)
        self.reader = pa.ipc.open_file(self.source)
        self.table = self.reader.read_all()
        self.indices = self._filter_indices()
        
        # Keep PyArrow column references for binary blob / O(1) zero-copy reads
        self._kp_column = self.table.column('keypoints') if 'keypoints' in self.table.column_names else None
        self._text_column = self.table.column('text') if 'text' in self.table.column_names else None
        self._class_id_column = self.table.column('class_id') if 'class_id' in self.table.column_names else None
        self._shape_column = self.table.column('shape') if 'shape' in self.table.column_names else None
        
        # Lazy lengths, computed only when requested by BucketSampler in the Main Process
        self._lengths_cache = None

    @property
    def lengths(self):
        """Sequence lengths for BucketSampler. Evaluated lazily to prevent worker overhead."""
        import numpy as np
        if self._lengths_cache is None:
            lengths = np.zeros(len(self.indices), dtype=np.int32)
            if self._shape_column is not None:
                for local_idx, table_idx in enumerate(self.indices):
                    shape_val = self._shape_column[table_idx].as_py()
                    lengths[local_idx] = shape_val[0] if shape_val else 0
            self._lengths_cache = lengths
        return self._lengths_cache

    def __getstate__(self):
        """Exclude unpicklable PyArrow objects from pickle state."""
        state = self.__dict__.copy()
        state.pop("source", None)
        state.pop("reader", None)
        state.pop("table", None)
        state.pop("indices", None)
        state.pop("_kp_column", None)
        state.pop("_text_column", None)
        state.pop("_class_id_column", None)
        state.pop("_shape_column", None)
        state.pop("_lengths_cache", None)
        return state

    def __setstate__(self, state):
        """Re-open the Arrow file in the worker process."""
        self.__dict__.update(state)
        self._open_file()

    def _filter_indices(self) -> List[int]:
        if self.split and 'split' in self.table.column_names:
            splits = self.table.column('split').to_pylist()
            return [i for i, s in enumerate(splits) if s == self.split]
        return list(range(len(self.table)))

    def process(self, indices: List[int] = None) -> Iterator[Dict]:
        """
        Yields rows with keypoints read as binary blobs.
        np.frombuffer() is near-zero-copy — no Python float objects created.
        """
        import numpy as np
        
        target_indices = indices if indices is not None else range(len(self.indices))
        
        for local_idx in target_indices:
            table_idx = self.indices[local_idx]
            
            # Binary blob → numpy: one memcpy, zero Python objects
            if self._kp_column is not None:
                kp_blob = self._kp_column[table_idx].as_py()
                kp = np.frombuffer(kp_blob, dtype=np.float32).copy()
                
                if self._shape_column is not None:
                    shape = self._shape_column[table_idx].as_py()
                    if shape:
                        kp = kp.reshape(*shape)
                kp = torch.from_numpy(kp)
            else:
                kp = torch.empty(0)
            
            text_val = self._text_column[table_idx].as_py() if self._text_column is not None else ""
            local_cols = self.table.column_names
            excluded = ['keypoints', 'text', 'shape']
            metadata = {}
            for col in local_cols:
                if col not in excluded:
                    val = self.table.column(col)[table_idx].as_py()
                    metadata[col] = val

            yield {
                "keypoints": kp,
                "text": text_val,
                "metadata": metadata
            }

    def __len__(self) -> int:
        return len(self.indices)

    def close(self):
        if hasattr(self, 'source') and self.source:
            self.source.close()
            self.source = None

@register("blocks", "SyntheticGenerativeSourceBlock")
class SyntheticGenerativeSourceBlock(Block):
    """
    On-The-Fly Generative Source Block.
    Provides Infinite Curriculum Learning by dynamically stitching Arrow sequences 
    based on deterministic (base_seed, epoch, idx) recipes.
    """
    def __init__(self, config: Dict):
        super().__init__(config)
        self.pack_path = config.get("pack_path")
        self.index_path = config.get("index_path")
        
        if not self.pack_path or not self.index_path:
            raise ValueError("SyntheticGenerativeSourceBlock requires pack_path and index_path")
            
        self.samples_per_epoch = config.get("samples_per_epoch", 50000)
        self.base_seed = config.get("base_seed", 42)
        self.phase = config.get("phase", "phase_a")
        self.phase_mix = config.get("phase_mix", None)
        
        # Generator controls
        self.template_quota = config.get("template_quota", 5000)
        self.semantic_quota = config.get("semantic_quota", 2000)
        self.clip_quota = config.get("clip_quota", 100)
        
        # Stitching params
        self.max_overlap = config.get("max_overlap", 3)
        self.high_value_joints = [44, 65]
        
        self.current_epoch = config.get("start_epoch", 0)
        self.memorize_limit = config.get("memorize_limit", None) # Overfitting diagnostic
        self._lengths_cache = None
        self._recipes_cache = None # Full pre-computed recipe list for the epoch
        self._table_cache = {}
        self._shape_cache = {} # Cache for shape columns as numpy arrays
        self._sampler = None
        self._frozen_recipes = None # [v034] Freeze 64 samples for overfit diagnostics
        
    @property
    def sampler(self):
        if self._sampler is None:
            self._sampler = self._get_sampler()
        return self._sampler

    def _get_sampler(self):
        import sys, os
        tools_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        try:
            from tools.synthetic_data_generator.generator import SyntheticSampler
        except ImportError:
            # Fallback path if running directly next to Universal-ML-v4 src
            from synthetic_data_generator.generator import SyntheticSampler
        
        return SyntheticSampler(
            self.pack_path, self.index_path,
            template_quota=self.template_quota,
            semantic_quota=self.semantic_quota,
            clip_quota=self.clip_quota,
            base_seed=self.base_seed
        )

    def set_epoch(self, epoch: int):
        self.current_epoch = epoch
        
        # [v035] DO NOT reset caches if we are in Frozen Harness mode
        if self.memorize_limit and self._frozen_recipes is not None:
            return
            
        self._lengths_cache = None 
        self._recipes_cache = None # Bust recipe cache on epoch change
        if self._sampler:
            self._sampler.reset_epoch()
        
        # EAGER GENERATION: Fill the cache NOW while we are in the Main Process.
        # This prevents "daemonic child" crashes on Windows where workers 
        # would otherwise receive a cleared cache.
        self.get_lengths()
        
    def _estimate_range(self, args):
        """Worker function for estimating lengths of PRE-GENERATED recipes."""
        import numpy as np
        recipe_chunk, shape_cache = args
        
        lengths = []
        for recipe in recipe_chunk:
            if not recipe or not recipe.get("clips"):
                lengths.append(1)
                continue
                
            est = 0
            for c in recipe["clips"]:
                file_path = c["file_path"]
                # Fallback for relocated caches
                if "asl_citizen_7ch" in file_path:
                    file_path = file_path.replace("asl_citizen_7ch_isolated", "asl_citizen_arrow").replace("asl_citizen_7ch", "asl_citizen_arrow")
                
                shapes = shape_cache.get(file_path)
                row_idx = c["row_index"]
                if shapes is not None and row_idx < len(shapes):
                    val = shapes[row_idx]
                    est += val[0] if val is not None and len(val) > 0 else 0
            
            # Conservative Estimation
            token_count = len(recipe.get("english", "").split())
            est += (token_count * 5)
                
            lengths.append(max(1, int(est)))
            
        return lengths

    def get_lengths(self):
        if self._lengths_cache is not None:
            return self._lengths_cache
            
        logger.info(f"Estimating sequences length for {self.samples_per_epoch} deterministic recipes (Epoch {self.current_epoch})...")
        
        # 1. Warm up the Shape Cache for major Arrow files
        sampler_obj = self.sampler
        
        # Find unique files by probing a few recipes
        test_indices = [0, self.samples_per_epoch // 2, self.samples_per_epoch - 1]
        unique_paths = set()
        for idx in test_indices:
            r = sampler_obj.sample_one(sample_seed=idx, phase=self.phase)
            if r:
                for c in r["clips"]:
                    p = c["file_path"]
                    if "asl_citizen_7ch" in p:
                        p = p.replace("asl_citizen_7ch_isolated", "asl_citizen_arrow").replace("asl_citizen_7ch", "asl_citizen_arrow")
                    unique_paths.add(p)
        
        for p in unique_paths:
            if p not in self._shape_cache:
                table = self._get_table(p)
                if 'shape' in table.column_names:
                    # Conversion to numpy once per file is the key to 10x startup speed
                    self._shape_cache[p] = table.column('shape').to_numpy()
                else:
                    self._shape_cache[p] = None
        
        # [v034] Overfitting Mode: Freeze recipes once and reuse them for every epoch
        if self.memorize_limit and self._frozen_recipes is not None and self._lengths_cache is not None:
            self._recipes_cache = self._frozen_recipes
            return self._lengths_cache

        # 2. SERIAL RECIPE SELECTION (Main Process)
        # We must do this serially to maintain perfect diversity/quota tracking in the sampler
        import hashlib
        import random
        
        logger.info(f"Generating {self.samples_per_epoch} recipes (Diversity mode)...")
        final_recipes = []
        
        recipe_rng_seed = f"{self.base_seed}_curriculum" if self.memorize_limit else f"{self.base_seed}_{self.current_epoch}_curriculum"
        recipe_rng = random.Random(recipe_rng_seed)
        
        # If memorize_limit is set, we only generate that many unique recipes
        num_to_gen = self.memorize_limit if self.memorize_limit else self.samples_per_epoch
        
        for i in range(num_to_gen):
            if self.phase_mix:
                phases = list(self.phase_mix.keys())
                weights = list(self.phase_mix.values())
                chosen_phase = recipe_rng.choices(phases, weights=weights, k=1)[0]
            else:
                chosen_phase = self.phase

            # Use a static seed for memorization to ensure it doesn't drift per epoch
            if self.memorize_limit:
                seed_str = f"{self.base_seed}_memorize_{i}"
            else:
                seed_str = f"{self.base_seed}_{self.current_epoch}_{i}"
                
            sample_seed = int(hashlib.sha256(seed_str.encode()).hexdigest(), 16) % (2**32)
            
            recipe = sampler_obj.sample_one(sample_seed=sample_seed, phase=chosen_phase)
            if recipe:
                recipe["chosen_phase"] = chosen_phase
            final_recipes.append(recipe)

        # 2.5 Infinite Mapping: If memorizing, repeat the small set to fill the epoch
        if self.memorize_limit:
            logger.info(f"[Memorization Mode] Repeating {len(final_recipes)} unique recipes to fill {self.samples_per_epoch} samples.")
            repeated_recipes = []
            for i in range(self.samples_per_epoch):
                repeated_recipes.append(final_recipes[i % len(final_recipes)])
            final_recipes = repeated_recipes
            
            # Store once and freeze forever
            if self._frozen_recipes is None:
                 self._frozen_recipes = final_recipes

        # 3. PARALLEL LENGTH ESTIMATION
        # Now that recipes are fixed, we can parallelize the slow Arrow probing
        from multiprocessing import current_process
        is_worker = "DataLoaderWorker" in current_process().name
        
        if self.samples_per_epoch > 2000 and not is_worker:
            num_workers = min(4, os.cpu_count() // 2 or 1)
            logger.info(f"Using {num_workers} processes for length estimation...")
            
            chunk_size = (self.samples_per_epoch + num_workers - 1) // num_workers
            chunks = []
            for i in range(num_workers):
                start = i * chunk_size
                end = min(start + chunk_size, self.samples_per_epoch)
                if start < end:
                    chunks.append((final_recipes[start:end], self._shape_cache))
            
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                all_lengths = list(executor.map(self._estimate_range, chunks))
            
            # Flatten results
            final_lengths = []
            for batch_lengths in all_lengths:
                final_lengths.extend(batch_lengths)
                
            self._lengths_cache = np.array(final_lengths, dtype=np.int32)
            self._recipes_cache = final_recipes
        else:
            # Serial estimation
            final_lengths = self._estimate_range((final_recipes, self._shape_cache))
            self._lengths_cache = np.array(final_lengths, dtype=np.int32)
            self._recipes_cache = final_recipes
            
        # 3. Audit Distribution & Logging
        from collections import Counter
        phases = [r["chosen_phase"] for r in self._recipes_cache if r]
        templates = [r["template"] for r in self._recipes_cache if r]
        semantics = []
        for r in self._recipes_cache:
             if r: semantics.extend(r.get("semantic_glosses", []))
             
        phase_dist = Counter(phases)
        temp_dist = Counter(templates)
        sem_dist = Counter(semantics)
        
        logger.info(f"Phase Distribution (Epoch {self.current_epoch}): {dict(phase_dist)}")
        logger.info(f"Top 10 Templates: {temp_dist.most_common(10)}")
        logger.info(f"Top 10 Semantics: {sem_dist.most_common(10)}")
        
        return self._lengths_cache

    def _get_table(self, file_path):
        import pyarrow as pa
        import os
        
        # Fallback for relocated caches (Ensures we use the full 14GB dataset, not small debug subsets)
        if "asl_citizen_7ch" in file_path:
            file_path = file_path.replace("asl_citizen_7ch_isolated", "asl_citizen_arrow")
            file_path = file_path.replace("asl_citizen_7ch", "asl_citizen_arrow")
            
        if not os.path.exists(file_path):
            # Final attempts
            if "asl_citizen_train.arrow" in file_path:
                file_path = "G:/PythonProjects/_for_classes/Sign2TextAI/data/training_ready/asl_citizen_arrow/asl_citizen_train.arrow"
            
        if file_path not in self._table_cache:
            source = pa.memory_map(file_path)
            reader = pa.ipc.open_file(source)
            self._table_cache[file_path] = {
                "source": source,
                "reader": reader,
                "table": reader.read_all()
            }
        return self._table_cache[file_path]["table"]

    @property
    def lengths(self):
        if self._lengths_cache is None:
            return self.get_lengths()
        return self._lengths_cache

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_table_cache", None)
        state.pop("_sampler", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Re-initialize the PyArrow cache dict and sampler for this worker
        self._table_cache = {}
        self._sampler = None
        
    def _score_overlap(self, tail_A, head_B, overlap_frames):
        if overlap_frames == 0: return float('inf')
        region_A = tail_A[-overlap_frames:, self.high_value_joints, :3]
        region_B = head_B[:overlap_frames, self.high_value_joints, :3]
        return torch.mean(torch.abs(region_A - region_B)).item()

    def _blend_clips(self, A, B):
        max_k = min(self.max_overlap, A.size(0), B.size(0))
        if max_k == 0: return torch.cat([A, B], dim=0)
            
        best_k, best_score = 0, float('inf')
        for k in range(1, max_k + 1):
            score = self._score_overlap(A, B, k)
            if score < best_score:
                best_score = score
                best_k = k
                
        if best_k == 0 or best_score == float('inf'):
            return torch.cat([A, B], dim=0)
            
        # Vectorized Blending
        frames_a = A[-best_k:]
        frames_b = B[:best_k]
        
        # alpha sequence (K, 1, 1)
        alphas = torch.linspace(1/(best_k+1), best_k/(best_k+1), best_k, device=A.device, dtype=A.dtype).view(-1, 1, 1)
        
        # Binary masks for valid joints (T, V)
        valid_a = torch.abs(frames_a[..., :2]).sum(dim=-1) > 1e-4
        valid_b = torch.abs(frames_b[..., :2]).sum(dim=-1) > 1e-4
        
        # Blend only where BOTH are valid
        mask_both = (valid_a & valid_b).unsqueeze(-1)
        blended = torch.lerp(frames_a, frames_b, alphas)
        
        # Where one is invalid, take the other
        mask_a_only = (valid_a & ~valid_b).unsqueeze(-1)
        mask_b_only = (~valid_a & valid_b).unsqueeze(-1)
        
        final_blended = torch.where(mask_both, blended, frames_a)
        final_blended = torch.where(mask_a_only, frames_a, final_blended)
        final_blended = torch.where(mask_b_only, frames_b, final_blended)
        
        if A.size(2) >= 6:
            final_blended[..., 3:6] = 0.0
            
        T_a = A.size(0)
        return torch.cat([A[:T_a - best_k], final_blended, B[best_k:]], dim=0)

    def process(self, indices: List[int] = None) -> Iterator[Dict]:
        import numpy as np
        import hashlib
        from multiprocessing import current_process
        
        # Determine if we are running inside a DataLoader worker
        proc_name = current_process().name
        is_worker = "DataLoaderWorker" in proc_name
        
        # SABOTAGE CUDA IN WORKERS:
        # If we are a worker, we must NEVER touch the GPU to avoid VRAM multiplication on Windows.
        # We force all local torch operations to the CPU.
        worker_device = "cpu"
        
        target_indices = indices if indices is not None else range(self.samples_per_epoch)
        
        if self._recipes_cache is None:
            # This should ONLY happen if DataLoader calls process without calling lengths property first
            # (which shouldn't happen with our BucketSampler)
            self.get_lengths()
            
        for idx in target_indices:
            # Deterministic: pull the pre-generated recipe from cache
            # This ensures workers NEVER drift from the sampler quotas used in bucketing
            if idx >= len(self._recipes_cache):
                continue
                
            recipe = self._recipes_cache[idx]
            if not recipe or not recipe.get("clips"):
                continue
                
            seq_tensor = None
            for clip_meta in recipe["clips"]:
                table = self._get_table(clip_meta["file_path"])
                kp_col = table.column('keypoints')
                shape_col = table.column('shape') if 'shape' in table.column_names else None
                
                row_idx = clip_meta["row_index"]
                if row_idx >= table.num_rows:
                    continue
                    
                kp_blob = kp_col[row_idx].as_py()
                kp = np.frombuffer(kp_blob, dtype=np.float32).copy()
                
                if shape_col is not None:
                    shape = shape_col[row_idx].as_py()
                    if shape:
                        kp = kp.reshape(*shape)
                kp_t = torch.from_numpy(kp)
                
                if seq_tensor is None:
                    seq_tensor = kp_t
                else:
                    seq_tensor = self._blend_clips(seq_tensor, kp_t)
                    
            if seq_tensor is None:
                continue
                
            yield {
                "keypoints": seq_tensor,
                "text": recipe["english"],
                "metadata": {
                    "class_id": -1,
                    "template": recipe.get("template", ""),
                    "glosses": recipe.get("surface_glosses", []),
                    "semantic_glosses": recipe.get("semantic_glosses", [])
                }
            }

    def __len__(self) -> int:
        return self.samples_per_epoch
