import re

arch_yaml = """
    # 0. Per-Channel Feature Normalization (GPU)
    - type: "FeatureNormalizationBlock"
      in_dim: 28

    # 1. Multi-Stream Spatial Attention
    - type: "ParallelStreamsBlock"
      streams:
        - name: "macro_body"
          layers:
            - type: "SelectNodesBlock"
              indices: [0,1,2,3,4,5,6,7, 8,9,10, 44, 65]
            - type: "LinearBlock"
              in_dim: 28
              out_dim: 128
              dropout: 0.2
            - type: "GraphMixerBlock"
              in_dim: 128
              out_dim: 128
              num_nodes: 13
            - type: "SpatialAttentionPool"
              in_dim: 128             
              
        - name: "micro_left_hand"
          layers:
            - type: "SelectNodesBlock"
              indices: [44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64]
            - type: "LinearBlock"
              in_dim: 28
              out_dim: 128
              dropout: 0.2
            - type: "GraphMixerBlock"
              in_dim: 128
              out_dim: 128
              num_nodes: 21
            - type: "SpatialAttentionPool"
              in_dim: 128
              
        - name: "micro_right_hand"
          layers:
            - type: "SelectNodesBlock"
              indices: [65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85]
            - type: "LinearBlock"
              in_dim: 28
              out_dim: 128
              dropout: 0.2
            - type: "GraphMixerBlock"
              in_dim: 128
              out_dim: 128
              num_nodes: 21
            - type: "SpatialAttentionPool"
              in_dim: 128
              
        - name: "micro_face"
          layers:
            - type: "SelectNodesBlock"
              indices: [11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43]
            - type: "LinearBlock"
              in_dim: 28
              out_dim: 64
              dropout: 0.2
            - type: "GraphMixerBlock"
              in_dim: 64
              out_dim: 64
              num_nodes: 33
            - type: "SpatialAttentionPool"
              in_dim: 64
              
    - type: "ConcatBlock"
      dim: -1
      
    # 2. FUSION LAYER 
    - type: "LinearBlock"
      in_dim: 448
      out_dim: 256
      dropout: 0.2
      
    # 3. Temporal Positional Encoding
    - type: "PositionalEncoding"
      in_dim: 256

    # 4. Transformers (Temporal) - Interleaved Downsampling
    - type: "ConformerBlock"
      in_dim: 256
      num_heads: 4
      dropout: 0.2
      cnn_kernel_size: 15     # Sequence is T~50
    - type: "ConformerBlock"
      in_dim: 256
      num_heads: 4
      dropout: 0.2
      cnn_kernel_size: 15

    # Temporal compression (T -> T/2)
    - type: "TemporalPoolBlock"
      stride: 2
      pool_type: "max"

    - type: "ConformerBlock"
      in_dim: 256
      num_heads: 4
      dropout: 0.2
      cnn_kernel_size: 7      # Sequence is T~25
    - type: "ConformerBlock"
      in_dim: 256
      num_heads: 4
      dropout: 0.2
      cnn_kernel_size: 7

    # 5. Classification Head
    - type: "TemporalAttentionPool"
      in_dim: 256             # (B, T, C=256) -> (B, C=256)
      
    - type: "LinearBlock"
      in_dim: 256
      out_dim: 2731 
      use_bn: false 
      activation: null 

logging:
  use_tensorboard: true

checkpointing:
  monitor_metric: "val_Accuracy"
  monitor_mode: "max"
  save_top_k: 3
"""

with open('config/asl_signnet_v12.yaml', 'r') as f:
    text = f.read()

match = re.search(r'  layers:.*(?=\n    # 0\.)', text, re.DOTALL)
if match:
    prefix = text[:match.end()]
    final_text = prefix + arch_yaml
    with open('config/asl_signnet_v12.yaml', 'w') as f:
        f.write(final_text)
else:
    print("Could not find layers anchor.")
