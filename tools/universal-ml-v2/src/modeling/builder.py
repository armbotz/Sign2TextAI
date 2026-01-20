import torch
import torch.nn as nn
from typing import Dict, Any, List
from src.core.registry import Registry
import importlib
import pkgutil
import sys
import os

def recursive_import(module_name):
    """Recursively import all submodules."""
    # Simplified: just import explicit paths we know for now
    # or walk path.
    # We'll hardcode imports for known 'src.modeling.layers' 
    # as dynamic walking is brittle in some envs.
    # Better: Ensure 'src.modeling' imports its children in __init__?
    # Or just iterate 'src/modeling/layers'
    
    base = "src.modeling.layers"
    try:
        importlib.import_module(f"{base}.common.graph")
        importlib.import_module(f"{base}.common.attention")
        importlib.import_module(f"{base}.blocks.stgcn")
        importlib.import_module(f"{base}.blocks.conformer")
        importlib.import_module(f"{base}.functional")
        importlib.import_module(f"{base}.combiners")
        importlib.import_module(f"{base}.atomic")
        importlib.import_module(f"{base}.common.embeddings")
    except ImportError as e:
        print(f"Builder Import Warning: {e}")

class SequentialMetaModel(nn.Module):
    def __init__(self, modules: List[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(modules)
        
    def forward(self, x, **kwargs):
        out = x
        for layer in self.layers:
            if isinstance(out, tuple): 
                out = out[0]
            try:
                out = layer(out)
            except TypeError:
                # Some blocks might expect mask in kwargs?
                # But our Atomic/Blocks mostly don't.
                # If they do, we need to pass kwargs.
                # ConformerBlock.forward(x, mask=None).
                out = layer(out, **kwargs)
                
        if isinstance(out, tuple):
            out = out[0]
        return out # Return Raw Tensor, not dict, so it can be composed

class EncoderDecoderMetaModel(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        
    def forward(self, x: torch.Tensor, tgt: torch.Tensor = None, **kwargs):
        """
        x: Source
        tgt: Target (shifted) for Decoder
        """
        # Encoder
        memory = self.encoder(x, **kwargs)
        
        # Decoder
        if tgt is None:
            raise ValueError("EncoderDecoderModel requires 'tgt' argument.")
            
        out = self.decoder(tgt, memory=memory, **kwargs)
        
        return {"out": out}

def build_sequential_layers(layers_cfg: List[Dict[str, Any]], current_input: torch.Tensor, prefix="Layer") -> (List[nn.Module], torch.Tensor):
    """
    Helper to build a list of layers sequentially with dry run.
    """
    modules = []
    device = torch.device('cpu')
    current_input = current_input.to(device)
    
    with torch.no_grad():
        for i, cfg in enumerate(layers_cfg):
            l_type = cfg.get("type")
            kwargs = {k: v for k, v in cfg.items() if k != "type"}
            
            # Auto-Dim Resolution
            resolved_kwargs = {}
            for k, v in kwargs.items():
                if v == "auto":
                    ndim = current_input.ndim
                    if ndim == 4:
                        dim_val = current_input.shape[1]
                    elif ndim == 3:
                        dim_val = current_input.shape[2]
                    elif ndim == 2:
                        dim_val = current_input.shape[1]
                    else:
                        raise ValueError(f"Cannot infer auto dim for rank {ndim}")
                    
                    resolved_kwargs[k] = dim_val
                elif isinstance(v, (list, tuple)) or hasattr(v, "__iter__") and not isinstance(v, str):
                    resolved_kwargs[k] = tuple(v)
                else:
                    resolved_kwargs[k] = v
            
            # Instantiate
            cls = Registry.get(l_type)
            layer = cls(**resolved_kwargs)
            
            # Dry Run Forward
            # WARNING: Decoder Blocks need 'memory' if they are TransformerDecoderBlock.
            # But here we are building SEQUENTIAL lists.
            # If we are building the DECODER list, and one layer is 'transformer_decoder',
            # it will fail if we just call layer(current_input).
            # We need to handle special layers or ensure 'transformer_decoder' is treated specially?
            # Or we assume 'transformer_decoder' is the ONLY layer in the decoder sequence?
             
            # Special Handling for DecoderBlock in Dry Run
            if "TransformerDecoderBlock" in cls.__name__:
                # We need a dummy memory.
                # We don't have it here easily unless passed.
                # But wait, this helper is generic.
                # For now, we hack it: Create dummy memory matching d_model
                d_model = layer.d_model
                # Memory: (B, T_src, C)
                dummy_memory = torch.randn(current_input.shape[0], 50, d_model) # 50 is arbitrary T_src
                out = layer(current_input, memory=dummy_memory)
            else:
                out = layer(current_input)
                
            if isinstance(out, tuple):
                current_input = out[0] 
            else:
                current_input = out
                
            modules.append(layer)
            print(f"[Builder] {prefix} {i} ({l_type}): Output Shape {current_input.shape}")
            
    return modules, current_input

def build_model(config: Dict[str, Any], dummy_input: torch.Tensor = None) -> nn.Module:
    """
    Constructs model with Dry Run initialization.
    """
    recursive_import("src.modeling")
    
    model_type = config.get("type", "sequential")
    
    if dummy_input is None:
        raise ValueError("Dummy input required for Dry Run.")
        
    if model_type == "sequential":
        layers_cfg = config.get("layers", [])
        modules, _ = build_sequential_layers(layers_cfg, dummy_input)
        return SequentialMetaModel(modules)
        
    elif model_type == "encoder_decoder":
        print("[Builder] Building Encoder...")
        encoder_cfg = config.get("encoder", [])
        encoder_modules, encoder_out = build_sequential_layers(encoder_cfg, dummy_input, prefix="Encoder")
        encoder = SequentialMetaModel(encoder_modules)
        
        print("[Builder] Building Decoder...")
        decoder_cfg = config.get("decoder", [])
        
        # Decoder Input (Dry Run)
        # We need to simulate 'tgt'.
        # Usually (B, T_tgt). But input to first layer might be embedding?
        # If first layer is Linear, it expects (B, T, V) or (B, T, C)?
        # Our config starts with "linear" mapping "token_ids" (indices)? No, TaskAdapter maps inputs.
        # If TaskAdapter maps "tgt" -> tensor, what is the shape?
        # If "tgt" is indices (B, T), and first layer is Linear? No, Linear expects float.
        # Typically we need an MEMBEDDING layer first.
        # THE CURRENT CONFIG HAS 'linear' IN DECODER?
        # Let's check config. It has NO Embedding layer in decoder start?
        # "Linear" in decoder... wait. "tgt" are indices.
        # We need nn.Embedding.
        # OR "tgt" is one-hot?
        # User config:
        # Decoder:
        # - type: embedding ... (Missing in config!)
        
        # Assuming we sort that out in Config.
        # Here we need dummy tgt.
        # If Embedding layer: dummy tgt is (B, T) Long.
        # If Linear layer: dummy tgt is (B, T, C) Float.
        # TaskAdapter for 'sequence_translation' creates 'tgt' as Indices?
        # Yes: "inputs['tgt'] = decoder_input" (Indices).
        # So first layer MUST be Embedding.
        
        # Let's create dummy input for decoder.
        # If first layer is Embedding, we pass LongTensor.
        # If Linear, we pass Float.
        # We'll peek at first decoder layer type.
        first_dec_type = decoder_cfg[0]["type"]
        if first_dec_type == "embedding":
             dummy_tgt = torch.randint(0, 100, (dummy_input.shape[0], 50)) # (B, 50)
        else:
             # Assume it's already projected or one-hot?
             # For now, let's assume Float for safety if Linear
             # But if it really requires indices, this will crash.
             # Let's assume (B, 50, 256) float if user forgot embedding
             dummy_tgt = torch.randn(dummy_input.shape[0], 50, encoder_out.shape[-1])

        decoder_modules, _ = build_sequential_layers(decoder_cfg, dummy_tgt, prefix="Decoder")
        decoder = SequentialMetaModel(decoder_modules)
        
        return EncoderDecoderMetaModel(encoder, decoder)

    elif model_type == "dual_encoder":
        from src.modeling.models.dual_encoder import SignCLIP, SimpleTextEncoder, BertTextEncoder
        
        print("[Builder] Building Video Tower (Encoder)...")
        # Video Encoder (Shared Architecture)
        # Assuming config["video_encoder"] is list of layers
        video_modules, video_out = build_sequential_layers(config["video_encoder"], dummy_input, prefix="VideoTower")
        video_encoder = SequentialMetaModel(video_modules)
        
        print("[Builder] Building Text Tower...")
        # Text Encoder
        text_cfg = config.get("text_encoder", {})
        enc_type = text_cfg.get("type", "simple")
        
        if enc_type == "bert":
             # Remove 'type' from kwargs if passing **text_cfg
             kwargs = {k:v for k,v in text_cfg.items() if k != "type"}
             text_encoder = BertTextEncoder(**kwargs)
        else:
             text_encoder = SimpleTextEncoder(**text_cfg)
        
        # Determine Embedding Dim
        # Assuming last layer of video tower projects to D OR we have linear heads.
        # SignCLIP wrapper adds projection heads.
        # We need to know expected output dim.
        embed_dim = config.get("embed_dim", 256)
        
        model = SignCLIP(video_encoder, text_encoder, embed_dim=embed_dim, temperature_init=config.get("temperature_init", 0.07))
        
        # Dry Run to Initialize LazyLinear (Video & Text Projections)
        print("[Builder] Initializing SignCLIP Lazy Layers...")
        
        if enc_type == "bert":
             dummy_text = ["Dummy text for initialization."] * dummy_input.shape[0] # List[str]
             # Batch size 1 usually
             if len(dummy_text) > 1: dummy_text = dummy_text[:1]
        else:
             # Dummy Text: (1, 10) Long
             dummy_text = torch.zeros((1, 10), dtype=torch.long)
             
        # Dummy Video: (1, ...) matches dummy_input batch 1
        dummy_vid = dummy_input[:1]
        
        try:
            with torch.no_grad():
                model(dummy_vid, dummy_text)
        except Exception as e:
            print(f"Warning: SignCLIP Dry Run failed ({e}). Lazy layers might not be initialized.")
            
        return model

    else:
        raise ValueError(f"Unknown model type: {model_type}")
