If powershell does not allow actiavtion of venv disable security: 
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# make venv
python -3.11 -m venv .venv

# activate env
.\.venv\Scripts\Activate.ps1

# istall dependencies
pip install -e .


python -m asl_pipeline.cli smoke-mp --video "C:\Users\stepk\OneDrive - California State University, Northridge\Documents\CLasses\COMP 490_L\Sign2TextAI\data\How2Sign\val_raw_videos\raw_videos\_2FBDaOPYig-3-rgb_front.mp4" --max-frames 300