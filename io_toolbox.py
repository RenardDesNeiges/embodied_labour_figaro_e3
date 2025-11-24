
import pandas as pd
import numpy as np
import jax
import jax.numpy as jnp


def prune(core,va,final,tot,labour_sat):
    zer_cols = set(core.sum(axis=0).index[core.sum(axis=0)==0])
    zer_rows = set(core.sum(axis=1).index[core.sum(axis=1)==0])
    # zer_final = set(final.sum(axis=1).index[final.sum(axis=1)==0])
    drop_sectors = zer_cols & zer_rows

    pruned_core = core.drop(columns=drop_sectors, index=drop_sectors)
    pruned_va = va.drop(columns=drop_sectors)
    pruned_final = final.drop(index=drop_sectors)
    pruned_tot = tot.drop(index=drop_sectors)
    pruned_labour_sat = labour_sat.drop(columns=drop_sectors)
    return pruned_core,pruned_va,pruned_final,pruned_tot,pruned_labour_sat

def get_figaro_e3(path='data/matrix_FIGARO-e-ic-io-D_ind-by-ind_millionEUR_2015.csv'):
    figaro_e3 = pd.read_csv(path)
    figaro_e3.index = figaro_e3['icioiRow']
    figaro_e3 = figaro_e3.drop(columns=['icioiRow'])
    core = figaro_e3.iloc[:-11,:-230]
    final = figaro_e3.iloc[:-11,-230:]
    va = figaro_e3.iloc[-11:,:-230]
    tot = figaro_e3.iloc[:-11,:].sum(axis=1)
    return core, final, va, tot.to_frame()


def get_toy_dataset(path='data/toy_examples.xlsx'):
    full_table = pd.read_excel(path,sheet_name='WIO_NonInvertible')
    full_table.index = full_table.iloc[:,0]
    full_table = full_table.drop(columns=['Unnamed: 0'])
    full_table.index.name = 'Consumption'
    core = full_table.iloc[:-6,:-4] 
    final = full_table.iloc[:-6,6:-1]
    va = full_table.iloc[6:8,:-4]
    tot = full_table.iloc[:-6,9:] 
    sat = full_table.iloc[11:,:-4]
    sat.index.name = 'satellite'
    return core, final, va, tot

def get_toy_sat(path='data/toy_examples.xlsx'):
    full_table = pd.read_excel(path,sheet_name='WIO_NonInvertible')
    full_table.index = full_table.iloc[:,0]
    full_table = full_table.drop(columns=['Unnamed: 0'])
    full_table.index.name = 'Consumption'
    sat = full_table.iloc[11:,:-4]
    sat.index.name = 'satellite'
    return sat

def get_figaro_labour_sat(path='data/matrix_FIGARO-e_employment_OCC_k_2015.csv'):
    sat = pd.read_csv(path)
    sat.index = sat['rowLabels']
    sat = sat.drop(columns='rowLabels')
    sat = sat.T
    return sat


def get_figaro_country_codes():
    countries_c2w = pd.read_excel('data/FIGARO_E3_Classification.xlsx',
                                sheet_name='Country resolution')
    countries_c2w = countries_c2w.set_index("code")["name"].to_dict()
    countries_w2c = pd.read_excel('data/FIGARO_E3_Classification.xlsx',
                                sheet_name='Country resolution')
    countries_w2c = countries_w2c.set_index("name")["code"].to_dict()
    return countries_c2w, countries_w2c

def get_figaro_industry_codes():
    industry_c2w = pd.read_excel('data/FIGARO_E3_Classification.xlsx',
                                sheet_name='Industry resolution')
    industry_c2w = industry_c2w.set_index("code")["description"].to_dict()
    industry_w2c = pd.read_excel('data/FIGARO_E3_Classification.xlsx',
                                sheet_name='Industry resolution')
    industry_w2c = industry_w2c.set_index("description")["code"].to_dict()
    return industry_c2w, industry_w2c

def get_figaro_collapsed_industry_codes():
    industry_c2w = pd.read_excel('data/FIGARO_E3_Classification.xlsx',
                                sheet_name='Collapsed Industry resolution')
    industry_c2w = industry_c2w.set_index("code")["description"].to_dict()
    industry_w2c = pd.read_excel('data/FIGARO_E3_Classification.xlsx',
                                sheet_name='Collapsed Industry resolution')
    industry_w2c = industry_w2c.set_index("description")["code"].to_dict()
    return industry_c2w, industry_w2c

def get_toy_country_codes():
    countries_c2w = pd.read_excel('data/toy_examples.xlsx',
                                    sheet_name='CountryCodes')
    countries_c2w = countries_c2w.set_index("code")["name"].to_dict()
    countries_w2c = pd.read_excel('data/toy_examples.xlsx',
                                sheet_name='CountryCodes')
    countries_w2c = countries_w2c.set_index("name")["code"].to_dict()
    return countries_c2w, countries_w2c

def get_toy_industry_codes():
    industry_c2w = pd.read_excel('data/toy_examples.xlsx',
                                sheet_name='IndustryCodes')
    industry_c2w = industry_c2w.set_index("code")["description"].to_dict()
    industry_w2c = pd.read_excel('data/toy_examples.xlsx',
                                sheet_name='IndustryCodes')
    industry_w2c = industry_w2c.set_index("description")["code"].to_dict()
    return industry_c2w, industry_w2c

@jax.jit
def fast_matrix_exp(A, n):
    def body_fun(i, state):
        prd, acc = state
        acc_new = acc + prd
        prd_new = prd @ A
        return (prd_new, acc_new)
    
    prd_0 = jnp.identity(A.shape[0], dtype=A.dtype)
    acc_0 = jnp.zeros_like(A)
    
    _, acc_final = jax.lax.fori_loop(0, n, body_fun, (prd_0, acc_0))
    return acc_final


def get_leontief(core, final, tot, va, N=30, cond_number = 1e-17):
    # N is the amount of recurrences to compute the Leontiev multiplier

    # the x vector is just the tot bloc
    x = np.array(tot).astype(float)

    # here we transpose x to ensure that we are dividing by the total column-wise and not row-wise
    A = np.nan_to_num(np.array((core/np.where(x.transpose() == 0, np.nan, x.transpose()))).astype(float),nan=0)
    
    R = np.nan_to_num(np.array((va/np.where(x.transpose() == 0, np.nan, x.transpose()))).astype(float),nan=0)

    # the y vector is obtained by summing final demand components
    y = np.array([final.sum(axis=1)]).astype(float).transpose() 

    if N==np.inf:
        B = np.linalg.pinv(np.identity(A.shape[0])-A,rcond=cond_number)
    else:
        # we use the matrix exponential because A is non-singular
        B = fast_matrix_exp(A,N) 
    return x,y,A,B,R


def get_sat_coefficients(sat, x):
    if sat.shape[0]>1:
        sat = sat.sum(axis=0)
    lb = np.array(sat).astype(float) # the l vector is obtained from the satellite accounts
    l = np.nan_to_num((lb/np.where(x.transpose() == 0, np.nan, x.transpose())).astype(float),nan=0)
    return lb, l
    
def collapse_industrial_resolution(df,rows=True,columns=True):
    df2 = df.copy()
    # Extract current levels

    if rows:
        lvl0 = df.index.get_level_values(0)       # AR, FIGW1, ...
        lvl1 = df.index.get_level_values(1)       # A01_A, A01_B, ...
        # Map the second level to groups: A01_A → A01, etc.
        lvl1_grouped = lvl1.map(lambda x: x.split("_")[0])
        df2.index = pd.MultiIndex.from_arrays([lvl0, lvl1_grouped],
                                            names=df.index.names)
        df2 = df2.groupby(level=[0, 1]).sum()
    if columns:
        lvl0 = df.columns.get_level_values(0)       # AR, FIGW1, ...
        lvl1 = df.columns.get_level_values(1)       # A01_A, A01_B, ...
        # Map the second level to groups: A01_A → A01, etc.
        lvl1_grouped = lvl1.map(lambda x: x.split("_")[0])
        df2.columns = pd.MultiIndex.from_arrays([lvl0, lvl1_grouped],
                                        names=df.columns.names)
        df2 = df2.groupby(level=[0, 1],axis=1).sum()
    return df2