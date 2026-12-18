from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'phase6'))
import market6
market6.D=D
if __name__=='__main__':market6.make()
