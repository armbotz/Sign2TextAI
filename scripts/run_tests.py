import argparse
import csv
import datetime
import os
import sys
import pytest

class CSVReporter:
    """A pytest plugin to capture test results and log them to a CSV file."""
    def __init__(self, csv_path, suite_name):
        self.csv_path = csv_path
        self.suite_name = suite_name
        self.results = []

    def pytest_runtest_makereport(self, item, call):
        if call.when == 'call':
            # Capture the result of the test execution
            status = 'PASSED' if call.excinfo is None else 'FAILED'
            if hasattr(call, 'wasxfail'):
                status = 'XFAIL'
            
            error_msg = str(call.excinfo.value) if call.excinfo else ""
            # Clean up error message for CSV
            error_msg = error_msg.replace('\n', ' ').strip()[:500] 

            self.results.append({
                'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'test_name': item.name,
                'file_path': os.path.relpath(item.fspath, os.getcwd()),
                'suite': self.suite_name,
                'status': status,
                'duration': round(call.duration, 4),
                'error_message': error_msg
            })

    def pytest_sessionfinish(self, session, exitstatus):
        # Determine headers
        headers = ['timestamp', 'test_name', 'file_path', 'suite', 'status', 'duration', 'error_message']
        
        file_exists = os.path.isfile(self.csv_path)
        with open(self.csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            if not file_exists:
                writer.writeheader()
            writer.writerows(self.results)

def main():
    parser = argparse.ArgumentParser(description="Sign2TextAI Master Test Runner")
    
    # Mode selection
    parser.add_argument(
        '--suite', 
        type=str, 
        default='all',
        choices=['all', 'backend', 'ml-v2', 'ml-v3', 'ml-v4', 'tools'],
        help="Which test suite to run (default: all)"
    )
    
    # Path filtering
    parser.add_argument(
        '--path', 
        type=str, 
        help="Run tests in a specific custom path (overrides --suite)"
    )

    # Output selection
    parser.add_argument(
        '--output', 
        type=str, 
        default='test_results.csv',
        help="Path to the output CSV log file (default: test_results.csv)"
    )

    # Verbosity
    parser.add_argument(
        '-v', '--verbose', 
        action='store_true',
        help="Show detailed pytest output in the terminal"
    )

    args = parser.parse_args()

    # Define suite mapping
    suite_map = {
        'all': ['.'],
        'backend': ['tests/test_backend.py'],
        'ml-v2': ['tools/universal-ml-v2/'],
        'ml-v3': ['tools/universal-ml-v3/'],
        'ml-v4': ['tools/universal-ml-v4/'],
        'tools': ['tools/']
    }

    # Determine paths to run
    test_paths = [args.path] if args.path else suite_map.get(args.suite, ['.'])
    
    # Prepare pytest arguments
    pytest_args = test_paths
    if args.verbose:
        pytest_args.append('-v')
    else:
        pytest_args.append('-q') # Quiet mode if not verbose (cleaner terminal)

    print(f"🚀 Starting Test Runner...")
    print(f"📦 Suite: {args.suite}")
    print(f"📂 Paths: {', '.join(test_paths)}")
    print(f"📝 Logging to: {args.output}")
    print("-" * 40)

    # Instantiate our custom CSV reporter plugin
    reporter = CSVReporter(args.output, args.suite)

    # Run pytest with the plugin
    exit_code = pytest.main(pytest_args, plugins=[reporter])

    print("-" * 40)
    if exit_code == 0:
        print("✅ All tests passed!")
    else:
        print(f"⚠️ Some tests failed (Exit Code: {exit_code})")
    print(f"📊 Results appended to {args.output}")

    sys.exit(exit_code)

if __name__ == "__main__":
    main()
