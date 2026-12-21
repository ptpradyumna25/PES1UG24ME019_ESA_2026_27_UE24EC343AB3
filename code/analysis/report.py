from process import *
import regions,subprocess,traceback,sys
def runfile(p):
 r=subprocess.run([sys.executable,p],capture_output=True)
 if r.returncode:raise RuntimeError(r.stderr.decode()[-2500:])
try:
 main()
 regions.main()
 runfile('code/analysis/extract.py')
 runfile('code/audit/check_numbers.py')
 runfile('code/plotting/plots.py')
except Exception:Path('logs/verification/report.err').write_text(traceback.format_exc());raise

