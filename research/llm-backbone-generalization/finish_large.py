"""Complete only the Qwen27 lane while GPU 3 is reserved externally."""
import argparse, time
from campaign import alive, record
from parallel_campaign import train_then_evaluate

def main():
    p=argparse.ArgumentParser();p.add_argument('--after-pid',type=int,required=True);a=p.parse_args()
    while alive(a.after_pid):time.sleep(30)
    record('large_lane_after_pause')
    train_then_evaluate('qwen27','0,2')
    record('large_lane_finished')
if __name__=='__main__':main()
