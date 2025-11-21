from io_toolbox import *
import numpy as np
import matplotlib.pyplot as plt

TOY = True
Leontief_Iter = 40

def check_precision(B,y,x,tol = 1e-3):
    check_vect = (B@y).flatten()
    ref_vect = x.flatten()
    return np.linalg.norm(check_vect-ref_vect,np.inf) < tol
    

def main() -> int:
    """ load the labels for countries and for industries"""
    if TOY:
        countries_c2w, countries_w2c = get_toy_country_codes()
        industry_c2w, industry_w2c = get_toy_industry_codes()
    else:
        countries_c2w, countries_w2c = get_figaro_country_codes()
        industry_c2w, industry_w2c = get_figaro_industry_codes()
    
    """ load the industry interconnection dataset """
    if TOY:
        core, final, va, tot = get_toy_dataset() # this is a 3 countries 2 sector example
    else:
        core, final, va, tot = get_figaro_e3() # this is the full figaro E-3 dataset

    # Convert the dataframe to use a multi-index 
    for df in [core,final,va]:
        if len(df.index[0].split('_',1))>1:
            df.index = df.index.str.split('_',n=1, expand=True)
            df.index =  pd.MultiIndex.from_tuples(df.index, names=['Country', 'Industry'])
        if len(df.columns[0].split('_',1))>1:
            df.columns = df.columns.str.split('_',n=1, expand=True)
            df.columns = pd.MultiIndex.from_tuples(df.columns,
                                                    names=['Country', 'Industry'])
            
    try:
        # compute the total & final demands (x and y), the 
        # technological coefficients (A) and the leontief multiplier (B)
        x,y,A,B = get_leontief(core, final,tot,Leontief_Iter) 
        print(f"B@y : {((B@y).flatten()[:5])}\nx   : {x.flatten()[:5]}")
        if not check_precision(B,y,x):
            raise ValueError('Imprecise Leontief multiplier')
    except:
        exit('Try again with a higher Leontief_Iter.')

    
    """ load the labour satelite accounts """
    if TOY: 
        # this is a 3 countries 2 sector example
        labour_sat = get_toy_sat() 
    else:
        # this is the full figaro E-3 labour sat accounts
        labour_sat = get_figaro_labour_sat() 
    lb, l = get_sat_coefficients(labour_sat,x)
    
    """ compute the embodied labour decomposition """
    S = np.diag(l.flatten())@B@np.diag(y.flatten())
    # create a pandas df with the data (and the relevant rows/columns)
    S_pd = pd.DataFrame(S, 
                    columns=core.columns, 
                    index=core.index)
    
    
    return 0


