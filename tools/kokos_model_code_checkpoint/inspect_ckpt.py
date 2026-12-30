import torch
path = r"checkpoints\popsign_aslcitizen_semlex4_gcn_big\best_model.pt"
ck = torch.load(path, map_location="cpu", weights_only=False)
print("Keys in checkpoint:")
for k in ck.keys():
    print(f"  {k}")
if "config" in ck:
    print("\nConfig:")
    for k, v in ck["config"].items():
        print(f"  {k}: {v}")
st = ck.get("ema_state", ck.get("model_state"))
print("\nState dict keys:")
for k in st.keys():
    print(f"  {k}")
print(f"Total keys: {len(st)}")
