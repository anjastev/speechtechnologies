from advanced import *
emotion_run({'ensemble':VotingClassifier([('lr',ep(.5,model=LogisticRegression(C=.1,max_iter=1000))),('mlp',ep(.5,128,mlp()))],voting='soft')},'emotion_ensemble')
