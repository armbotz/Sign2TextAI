import os
from pathlib import Path
from typing import Dict, Any
import datetime

def generate_html_report(run_dir: str, config: Dict[str, Any], metrics: Dict[str, float]):
    """
    Generates a simple HTML report for the training run.
    """
    run_path = Path(run_dir)
    report_path = run_path / "report.html"
    
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Training Report - {timestamp}</title>
        <style>
            body {{ font-family: sans-serif; margin: 20px; }}
            h1, h2 {{ color: #333; }}
            .card {{ border: 1px solid #ddd; padding: 15px; margin-bottom: 20px; border-radius: 5px; }}
            table {{ border-collapse: collapse; width: 100%; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #f2f2f2; }}
            pre {{ background-color: #f8f8f8; padding: 10px; overflow-x: auto; }}
        </style>
    </head>
    <body>
        <h1>Training Report</h1>
        <p>Generated on: {timestamp}</p>
        
        <div class="card">
            <h2>Summary</h2>
            <table>
                <tr><th>Metric</th><th>Value</th></tr>
                {"".join(f"<tr><td>{k}</td><td>{v:.4f}</td></tr>" for k, v in metrics.items())}
            </table>
        </div>
        
        <div class="card">
            <h2>Configuration</h2>
            <pre>{_dict_to_yaml_html(config)}</pre>
        </div>
        
        <div class="card">
            <h2>Output Directory</h2>
            <p><code>{run_dir}</code></p>
        </div>
    </body>
    </html>
    """
    
    with open(report_path, "w") as f:
        f.write(html_content)
        
    return report_path

def _dict_to_yaml_html(d: Dict, indent=0) -> str:
    """Simple recursive dict to yaml-like string converter for HTML display."""
    html = ""
    prefix = "  " * indent
    for k, v in d.items():
        if isinstance(v, dict):
            html += f"{prefix}{k}:\n{_dict_to_yaml_html(v, indent+1)}"
        else:
            html += f"{prefix}{k}: {v}\n"
    return html
