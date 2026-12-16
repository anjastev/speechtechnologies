from advanced import *
emotion_run({'LR_C01':ep(.0,model=LogisticRegression(C=.1,max_iter=1000)), 'LR_C1':ep(0,model=LogisticRegression(C=1,max_iter=1000)), 'MLP_PCA128':ep(0,128,mlp()), 'MLP_PCA256':ep(0,256,mlp())},'emotion_optimization')
