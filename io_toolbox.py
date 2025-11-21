
import pandas as pd
import numpy as np
import jax
import jax.numpy as jnp


def get_figaro_e3(path='data/matrix_FIGARO-e-ic-io-D_ind-by-ind_millionEUR_2015.csv'):
    figaro_e3 = pd.read_csv(path)
    figaro_e3.index = figaro_e3['icioiRow']
    figaro_e3 = figaro_e3.drop(columns=['icioiRow'])
    core = figaro_e3.iloc[:-11,:-230]
    final = figaro_e3.iloc[:-11,-230:]
    va = figaro_e3.iloc[-11:,:-230]
    tot = figaro_e3.iloc[:-11,:].sum(axis=1)
    return core, final, va, tot


def get_toy_dataset(path='data/toy_examples.xlsx'):
    full_table = pd.read_excel(path,sheet_name='WIO_SimpleExample')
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
    full_table = pd.read_excel(path,sheet_name='WIO_SimpleExample')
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


def get_leontief(core, final, tot, N=30):
    # N is the amount of recurrences to compute the Leontiev multiplier

    # the x vector is just the tot bloc
    x = np.array(tot).astype(float)

    # here we transpose x to ensure that we are dividing by the total column-wise and not row-wise
    A = np.nan_to_num(np.array((core/np.where(x.transpose() == 0, np.nan, x.transpose()))).astype(float),nan=0)

    # the y vector is obtained by summing final demand components
    y = np.array([final.sum(axis=1)]).astype(float).transpose() 

    # we use the matrix exponential because A is non-singular
    B = fast_matrix_exp(A,N) 
    return x,y,A,B


def get_sat_coefficients(sat, x):
    if sat.shape[0]>1:
        sat = sat.sum(axis=0)
    lb = np.array(sat).astype(float) # the l vector is obtained from the satellite accounts
    l = np.nan_to_num((lb/np.where(x.transpose() == 0, np.nan, x.transpose())).astype(float),nan=0)
    return lb, l
    