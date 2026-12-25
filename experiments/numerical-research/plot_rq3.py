"""Plot the completed RQ3 D9 report. No new reconstruction or IK."""
import argparse
from pathlib import Path
from research.rq3_plots import render


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=Path('experiments/numerical-research/RQ-3/reports/d9-20261224-v1'))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(argv)
    print(render(args.report,args.out))


if __name__=='__main__':main()
