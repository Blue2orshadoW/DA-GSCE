"""Optional reconstruction of a missing accepted TRAIN/VALID cache; no downloads."""
import argparse
from common import ROOT,event
from profile_data import prepare_profile_data
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['CH_SIMS','CH_SIMSV2','MOSI']);p.add_argument('--data',required=True);p.add_argument('--descriptions',required=True);p.add_argument('--cache-root',required=True);a=p.parse_args()
 s=prepare_profile_data(a.dataset,a.data,a.descriptions,a.cache_root);event('cache_ready',cache=str(s.path),TEST_used=False)
