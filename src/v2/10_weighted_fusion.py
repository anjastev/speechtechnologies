from advanced import *
emotion_run({f'weight_{w}':ep(w,128,mlp()) for w in [0,.25,.5,1,2]},'weighted_fusion')
