from exp9_dict import *
def grade():
    v=Voice(); m=Grammar(v,620)
    row=[]
    for g in train_groups(m.test):
        truth=labels(g)[:-1]
        words=[dict(hanzi=x['hanzi'],onset=x['onset'],tone=x['tone']) for x in g]
        found=[truth]
        for short,long,lexical in [(.0,.0,0.),(.53,.4,.4),(.87,.56,.88),(1.24,.66,.52)]:
            found.append(m.apply_words(words,ParseCfg(lexical=lexical,short=short,long=long)))
        row.extend(np.array(found).T)
    a=np.array(row)
    print('n',len(a))
    for i in range(1,5):
        q=a[:,i]
        print(i)
        for l in (1,2,3,4):
            r=a[:,0]>=l
            tp=(r&(q>=l)).sum()
            print(l,int(r.sum()),int((q>=l).sum()),int(tp),round(float(2.*tp/((q>=l).sum()+r.sum())),4))
if __name__=='__main__':grade()
