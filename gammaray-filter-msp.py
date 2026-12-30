#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 27 13:12:16 2022

@author: st3105
"""
import argparse
from pathlib import Path
import random
import math


def parse_args():
    parser = argparse.ArgumentParser(
        description='Apply gamma-ray selection effects to a simulated MSP population.'
    )

    parser.add_argument(
        '--input',
        type=Path,
        required=True,
        help='Path to all-radio.csv from the MSP radio synthesis.'
    )

    parser.add_argument(
        '--fermi-map',
        type=Path,
        required=True,
        help='Path to the Fermi-LAT sensitivity map in FITS format.'
    )

    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Directory to create for the gamma-ray catalogs.'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed for reproducible simulations (0 to 4294967295).'
    )

    args = parser.parse_args()

    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("Seed must be an integer between 0 and 4294967295.")

    args.input = args.input.expanduser().resolve()
    args.fermi_map = args.fermi_map.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().absolute()

    if not args.input.is_file():
        parser.error(f"Radio catalog does not exist: {args.input}")

    if args.input.name == 'detect-radio.csv':
        parser.error("Use all-radio.csv as the input for gamma-ray selection.")

    if not args.fermi_map.is_file():
        parser.error(f"Fermi sensitivity map does not exist: {args.fermi_map}")

    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    return args


args = parse_args()

import numpy as np
import pandas as pd
import healpy as hp
import scipy.stats as stats
from scipy.stats import truncnorm

#Set random seeds if specified
if args.seed is not None:
    random.seed(args.seed)
    np.random.seed(args.seed)

path_out = args.output_dir
path_fermi_map = args.fermi_map

#Read the full simulated radio population
df_result = pd.read_csv(args.input)

c=299792458.0 
beaming_frac = 1.0 #Only relevant for Gonthier+ 2018 models

cols = df_result.columns[df_result.dtypes.eq('object')]
df_result[cols] = df_result[cols].apply(pd.to_numeric, axis=1)

#Unit conversions:
df_result['dist_cm'] = df_result['dist'] * 3.086*10.0**21
df_result['pdot_gon'] = df_result['pdot_int'] / 10.0**(-21)

epsilon = [math.acos(random.random()) for _ in range(len(df_result))]
df_result['epsilon'] = epsilon

#Read the Fermi-LAT sensitivity map and find the sensitivity at the position of each psrpoppy generated msp
sensitivity_map = hp.read_map(path_fermi_map)

gl = np.array(df_result['gl'])
gb = np.array(df_result['gb'])

sens_calc = lambda l, b : hp.get_interp_val(sensitivity_map, l, b, lonlat=True)
df_result['sens_limit'] = np.float64(sens_calc(gl, gb))

#Create the output directory before applying gamma-ray selection
path_out.mkdir(parents=True, exist_ok=False)

#Define functions to find luminosties using different models, flux and edot below.

def g_lum_gon(p, alpha, pd, beta, f):  
    """Correct value for the constant is in an email from Pete Gonthier. The one in the paper is wrong."""
    g_lum = 4.248 * 10.0**(47) * p**(alpha) * pd**(beta) * f 
    return g_lum

def g_lum_2dplane(b, edot, p):
    """Luminosity using the 2D fundamental plane. Eq 6 in Kalapotharakos et. al. 2019.
    Output is in erg/s. Input B should be in Gauss, edot in erg/s. period in seconds"""
    r_star = 10**6 #cm
    b_star = ( (edot * c**3 * p**4)/(4*np.pi**4 * r_star**6) * 1.5 )**(0.5)
    g_lum = 3*10.0**15 * b_star**0.11 * edot**0.51
    return g_lum

def calc_ecut(method, edot):
    """Calcute the cut-off energy e_cut to be used in Fundamental Plane realtions.
    Input is edot in erg/s and output is e_cut in MeV"""
    if method == 'median':
        a_e = 0.18
        b_e = 2.83
        log_e_cut = a_e * np.log10(edot / (10**(34.5))) + b_e 
        e_cut = 10**(log_e_cut) #in MeV
    elif method == 'sample':
        mean = 3.458
        std_dev = 0.181
        amp = 0.988
        log_e_cut = np.random.normal(loc=mean, scale=std_dev, size=len(df_result)) * amp
        e_cut = 10**log_e_cut
    elif method == 'quad':
        a_e = -0.04968
        b_e = 3.51984
        c_e = -61.8024
        log_e = a_e * (np.log10(edot))**2 + b_e * np.log10(edot) + c_e #In GeV
        e_cut_gev = 10**(log_e)
        e_cut = e_cut_gev * 1000
    else:
        raise ValueError(f"Unsupported e_cut findind method: {method}. Please select median or sample")
    return e_cut
    
def g_lum_3dplane(b, edot, e_cut, p):
    """Luminosity using the 3D fundamental plane of eq 9 in Kalapotharakos et al 2022. 
    Eq 2.28 and table 3 in Ploeg et. al. 2020 used to get e_cut. We're using the median of e_cut to be e_cut.
    Output is in erg/s. Input B should be in Gauss, edot in erg/s, period in seconds, e_cut in MeV."""
    r_star = 10**6 #cm
    b_star = ( (edot * c**3 * p**4)/(4*np.pi**4 * r_star**6) * 1.5 )**(0.5)
    g_lum = 3*10.0**14.3 * e_cut**1.39 * b_star**0.12 * edot**0.39
    return g_lum


def g_lum_bpl(u, alpha1, alpha2, l_min, l_max, l_break):
    """Sample from a broken powerlaw to find luminosity. Outlined in Bartels et. al. (2018) paper in eq 5c.
    Using inverse transform sampling."""
    #first find the normalisation
   
    i1 = ((l_break)**(1-alpha1) - (l_min)**(1-alpha1)) / (1-alpha1)
    i2 = (l_break**(alpha2 - alpha1))*((l_max)**(1-alpha2) - (l_break)**(1-alpha2)) / (1-alpha2)    
    
    k = 1.0 / (i1 + i2)
    divison_val = i1 * k
    
    #following the method of https://github.com/grburgess/brokenpl_sample/blob/master/sample_broken_power_law.ipynb 
    #where they use bernoulli trials and booleans instead of an if/else.
    
    y = np.empty_like(u)
    idx = stats.bernoulli.rvs(divison_val, size=len(u)).astype(bool)

    #inverse transform sample the lower part for the "successes"
    y[idx] = np.power(
        u[idx] * (np.power(l_break, 1.0 - alpha1) - np.power(l_min, 1.0 - alpha1))
        + np.power(l_min, 1.0 - alpha1),
        1.0 / (1 - alpha1),
        )
    
    #inverse transform sample the upper part for the "failures"
    y[~idx] = np.power(
        u[~idx] * (np.power(l_max, 1.0 - alpha2) - np.power(l_break, 1.0 - alpha2))
        + np.power(l_break, 1.0 - alpha2),
        1.0 / (1 - alpha2),
        )
    return y

def g_lum_lognorm(l_min, l_max, mean, stdev, size):
    l_mi, l_ma = np.log10(l_min) , np.log10(l_max)
    a, b = (l_mi - mean) / stdev, (l_ma - mean) / stdev
    rv = truncnorm(a=a, b=b)
    l = 10.0**(rv.rvs(size=size) * stdev + mean) 
    return l
 
def g_flux_calc(g_lum, d):
    g_flux = g_lum / ((4.0*np.pi*beaming_frac)*d**2)
    return g_flux

def edot_calc(pdot, p):
    """Finds edot using HPA eq 3.5. Period should in seconds. Output is in erg/s """
    M = 1.4 * 1.988 * 10**33 #mass of NS in grams
    R = 10**6 # Radius of NS in cm
    I = 2/5 * M * R**2
    edot = 4 * np.pi**2 * I * (pdot) * (p)**(-3)
    return edot      

def g_flux_beamed_song(g_lum, edot, dist):
    """
    Calculate the gamma-ray flux considering beaming factors from Song+2024.
    g_lum: gamma-ray luminosities
    edot: spindown power values
    dist: distances

    Out: gamma-ray flux values accounting for beaming
    """
    #make sure inputs to numpy arrays
    g_lum = np.array(g_lum)
    edot = np.array(edot)
    dist = np.array(dist)

    #make sure all inputs have the same length
    if not (len(g_lum) == len(edot) == len(dist)):
        raise ValueError("Input arrays must have the same length")

    #set beaming factor based on edot
    f_g = np.zeros_like(edot)
    f_g[edot > 10**38] = 0.92
    f_g[(10**37 < edot) & (edot <= 10**38)] = 0.82
    f_g[(10**36 < edot) & (edot <= 10**37)] = 0.67
    f_g[(10**35 < edot) & (edot <= 10**36)] = 0.50
    f_g[(10**33 < edot) & (edot <= 10**35)] = 0.40
    f_g[edot <= 10**33] = 0.30

    #calculate gamma-ray flux with random beaming factor
    gflux = np.zeros_like(g_lum)
    for i in range(len(g_lum)):
        if random.random() <= f_g[i]:  # Flux is beamed
            gflux[i] = g_lum[i] / (4 * np.pi * dist[i]**2)
        else:  # Flux is zero if not beamed
            gflux[i] = 0

    return gflux

def g_flux_calc_beamed(g_lum, d, alpha, epsilon):
    
    result = []
    for a, b, c, d in zip(g_lum, d, alpha, epsilon):
        if c < -d + 0.6109:
            result.append(a / (4.0*np.pi*1.9 * b**2))
        else:
            result.append(a / (4.0*np.pi*1.0 * b**2))
    return pd.Series(result)


#Initialize dictionary which will store the dataframes for each luminosity model
dfs_detected = {}
dfs_all = {}
results = {}

#The detector which calculates luminosity using a model and applies fermi flux cutoff
def detector(lum, all_df=False):
    """
    This is the "detector" function which outputs how many MSPs would be detected for the selected 
    luminsoty model. It also gives a dataframe which has all the detected MSPs.
    If all_df=True, it also outputs a dataframe which is same as df_result plus a coloumn with luminosities 
    for all MSPs for the selected model.
    """
       
    if lum == 'gon':
        models = {
            'tpc': {'alpha': -2.12, 'beta': 0.82, 'f': 0.0122}, #The default f was:0.0122
            'og': {'alpha': -1.93, 'beta': 0.75, 'f': 0.0116}, #The default f was:0.0116
            'pspc': {'alpha': -2.43, 'beta': 0.90, 'f': 0.0117}} #The default f was:0.0117
        
        for model in models:
            model_params = models[model]
            df_result['L_gamma_ergs'] = g_lum_gon(df_result['p_ms'], model_params['alpha'], df_result['pdot_gon'], model_params['beta'], model_params['f']) * 1.602176 * 10.**(-12)
            df_result['log-l'] = np.log10(df_result['L_gamma_ergs'])
            df_result['log-l'] = df_result.apply(lambda row: row['log-l'] + np.random.normal(0.0, 0.2), axis=1)
            df_result['L_gamma_ergs'] = 10**df_result['log-l']
            df_result['g_flux'] = g_flux_calc(df_result['L_gamma_ergs'], df_result['dist_cm'])
            df_name = f'{model}'
            dfs_detected[df_name] = df_result[df_result.g_flux >=  df_result['sens_limit']]
            results[df_name] = f"Number of detected pulsars for {df_name} model:", len(dfs_detected[df_name])
            if all_df == True:
                dfs_all[df_name] = df_result[df_result.g_flux >= 1.0e-97]
        return results, dfs_detected, dfs_all
                
    elif lum == 'bpl':
        t = np.random.uniform(0,1, len(df_result))
        df_result['L_gamma_ergs'] = g_lum_bpl(t, 0.97,2.60,10.0**30,10.0**37,10.0**33.24)
        df_result['g_flux'] = g_flux_calc(df_result['L_gamma_ergs'], df_result['dist_cm'])
        dfs_detected['bpl'] = df_result[df_result.g_flux >=  df_result['sens_limit']]
        results['bpl'] = "Number of detected pulsars for Broken Power Law L:", len(dfs_detected['bpl'])
        if all_df == True:
            dfs_all['bpl'] = df_result[df_result.g_flux >= 1.0e-97]
        return results, dfs_detected, dfs_all


    elif lum == '2dplane':
        df_result['L_gamma_ergs'] = g_lum_2dplane(df_result['B']*10.0**8, df_result['edot'], df_result['p_s'])
        df_result['log-l'] = np.log10(df_result['L_gamma_ergs'])
        df_result['log-l'] = df_result.apply(lambda row: row['log-l'] + np.random.normal(0.0, 0.2), axis=1)
        df_result['L_gamma_ergs'] = 10**df_result['log-l']
        df_result['g_flux'] = g_flux_calc(df_result['L_gamma_ergs'], df_result['dist_cm'])
        dfs_detected['2dplane'] = df_result[df_result.g_flux >=  df_result['sens_limit']]
        results['2dplane'] = "Number of detected pulsars for 2D Fundamental plane L:", len(dfs_detected['2dplane'])
        if all_df == True:
            dfs_all['2dplane'] = df_result[df_result.g_flux >= 1.0e-97]
        return results, dfs_detected, dfs_all
    
    elif lum == '3dplane':
        df_result['e_cut'] = calc_ecut('sample', df_result['edot'])
        df_result['L_gamma_ergs'] = g_lum_3dplane(df_result['B']*10.0**8, df_result['edot'], df_result['e_cut'], df_result['p_s'])
        df_result['log-l'] = np.log10(df_result['L_gamma_ergs'])
        df_result['log-l'] = df_result.apply(lambda row: row['log-l'] + np.random.normal(0.0, 0.2), axis=1)
        df_result['L_gamma_ergs'] = 10**df_result['log-l']
        df_result['g_flux'] = g_flux_calc(df_result['L_gamma_ergs'], df_result['dist_cm'])
        dfs_detected['3dplane'] = df_result[df_result.g_flux >=  df_result['sens_limit']]
        results['3dplane'] = "Number of detected pulsars for 3D Fundamental plane L:", len(dfs_detected['3dplane'])
        if all_df == True:
            dfs_all['3dplane'] = df_result[df_result.g_flux >= 1.0e-97]
        return results, dfs_detected, dfs_all

        
    elif lum == 'loglum':
        df_result['L_gamma_ergs'] = g_lum_lognorm(10.0**30, 10.0**37, 32.61, 0.63, len(df_result))
        df_result['g_flux'] = g_flux_calc(df_result['L_gamma_ergs'], df_result['dist_cm'])
        dfs_detected['loglum'] = df_result[df_result.g_flux >=  df_result['sens_limit']]
        results['loglum'] = "Number of detected pulsars for Log-normal L:", len(dfs_detected['loglum'])
        if all_df == True:
            dfs_all['loglum'] = df_result[df_result.g_flux >= 1.0e-97]
        return results, dfs_detected, dfs_all

    return results, dfs_detected


lums = {'3dplane', '2dplane','loglum', 'bpl'}  

for l in lums:
    df_name = f'{l}'
    detector(df_name, all_df=False) 
    dfs_detected[df_name].to_csv(path_out / f'detc-{df_name}.csv', index=False)

result_gon, df_deteced_gon, df_all_gon  = detector('gon', all_df=True)

df_deteced_gon['tpc'].to_csv(path_out / 'detc-tpc.csv', index=False)
df_deteced_gon['og'].to_csv(path_out / 'detc-og.csv', index=False)
df_deteced_gon['pspc'].to_csv(path_out / 'detc-pspc.csv', index=False)
