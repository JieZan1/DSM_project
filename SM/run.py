# from adbench.baseline.PyOD import PYOD
# from adbench.baseline.GANomaly.run import GANomaly
# from baselines.dagmm import DAGMM
# from baselines.drocc import DROCC
# from baselines.normalizing_flow import FlowModel
# from baselines.goad import GOAD
# from baselines.icl import ICL
# from baselines.vae import Vae
# from baselines.slad.slad import SLAD
# from baselines.deep_iforest.dif import DIF
# from baselines.score_matching_dsm_adaptive_sigma import ScoreMatching
# from baselines.score_matching_ssm import ScoreMatching_SSM
#from baselines.Multiscale_SM2 import NCSN
# from baselines.score_matching_adaptive_s_to_l import ScoreMatching_s_to_l
# from baselines.score_matching_ascending_sigma_early_stop import ScoreMatching_s_to_l

from baselines.SM_std_dispersion import ScoreMatching_std_dispersion #The target model to optimize performance
from baselines.SM_visualize_all_metrics_dsm import ScoreMatching_visualize_all_metrics_dsm
from baselines.SM_neighbor_difference import ScoreMatching_neighbor_difference
from baselines.SM_time_embedding import ScoreMatching_time_embedding
from baselines.SM_fixed_randn import ScoreMatching_fixed_randn
from baselines.SM_dsm import ScoreMatching_dsm
from baselines.SM_angle_from_mean import ScoreMatching_angle_from_mean
from baselines.SM_test_for_best_predict import ScoreMatching_test_for_best_predict
from baselines.SM_scaler import ScoreMatching_scaler
from baselines.SM_X_test_as_metric import ScoreMatching_X_test_as_metric
from baselines.SM_uniform_noise import ScoreMatching_uniform_noise
from baselines.SM_low_vs_high import ScoreMatching_low_vs_high
from baselines.SM_base_annealing import ScoreMatching_base_annealing
from baselines.SM_predict_SVM import ScoreMatching_predict_SVM
from baselines.SM_EE import ScoreMatching_predict_EE
from baselines.SVM import SVM
from baselines.SM_knn import ScoreMatching_knn
from baselines.SM_nb_cosine import ScoreMatching_nb_cosine
from baselines.SM_discrete_sigma import ScoreMatching_discrete_sigma
from baselines.SM_norm import ScoreMatching_norm
import argparse
import numpy as np

# from diffusion.dte import DTECategorical, DTEInverseGamma
# from diffusion.non_param_dte import DTENonParametric
# from diffusion.ddpm import DDPM

import os
import pandas as pd

import time

from adbench.myutils import Utils

import sklearn.metrics as skm
from data_generator import DataGenerator

def low_density_anomalies(test_log_probs, num_anomalies):
    """ Helper function for the F1-score, selects the num_anomalies lowest values of test_log_prob
    """
    anomaly_indices = np.argpartition(test_log_probs, num_anomalies-1)[:num_anomalies]
    preds = np.zeros(len(test_log_probs))
    print(f"The model output: {anomaly_indices[:10]}")
    preds[anomaly_indices] = 1
    return preds

def main(args):
    seed = args.seed
    setting = args.setting
    target_model = args.model
    
    dir = './results/' + setting + '/'
    
    if not os.path.exists(dir):
        os.makedirs(dir)
    
    if "semi" in setting:
        datagenerator = DataGenerator(seed = seed, test_size=0.5, normal=True) # data generator
    else:
        datagenerator = DataGenerator(seed = seed, test_size=0, normal=False) # data generator
    
    utils = Utils() # utils function
    utils.set_seed(seed)
    
    model_dict = {}

    # # Select models
    # for _ in ['IForest', 'OCSVM', 'COPOD', 'ECOD', 'FeatureBagging', 'HBOS', 'KNN', 'LODA',
    #                   'LOF', 'MCD', 'PCA', 'DeepSVDD']:
    #     model_dict[_] = PYOD
        
    # model_dict['DAGMM'] = DAGMM
    # model_dict['DROCC'] = DROCC
    # model_dict['GOAD'] = GOAD
    # model_dict['ICL'] = ICL
    # model_dict['PlanarFlow'] = FlowModel
    # model_dict['DDPM'] = DDPM
    # model_dict['DTE-IG'] = DTEInverseGamma
    # model_dict['DTE-C'] = DTECategorical
    # model_dict['VAE'] = Vae
    # model_dict['GANomaly'] = GANomaly
    # model_dict['SLAD'] = SLAD
    # model_dict['DIF'] = DIF
    #model_dict['SM2'] = ScoreMatching2
    # model_dict['NCSN'] = NCSN
    #model_dict['MSSM'] = NCSN
    #
    # model_dict['SM_ssm'] = ScoreMatching_SSM
    # model_dict['SM_dsm'] = ScoreMatching
    model_dict['ScoreMatching_std_dispersion'] = ScoreMatching_std_dispersion
    model_dict['ScoreMatching_visualize_all_metrics_dsm'] = ScoreMatching_visualize_all_metrics_dsm
    model_dict['ScoreMatching_neighbor_difference'] = ScoreMatching_neighbor_difference
    model_dict['ScoreMatching_time_embedding'] = ScoreMatching_time_embedding
    model_dict['ScoreMatching_fixed_randn'] = ScoreMatching_fixed_randn
    model_dict['ScoreMatching_dsm'] = ScoreMatching_dsm
    model_dict['ScoreMatching_angle_from_mean'] = ScoreMatching_angle_from_mean
    model_dict['ScoreMatching_test_for_best_predict'] = ScoreMatching_test_for_best_predict
    model_dict['ScoreMatching_scaler'] = ScoreMatching_scaler
    model_dict['ScoreMatching_X_test_as_metric'] =  ScoreMatching_X_test_as_metric
    model_dict['ScoreMatching_uniform_noise'] =  ScoreMatching_uniform_noise
    model_dict['ScoreMatching_low_vs_high'] = ScoreMatching_low_vs_high
    model_dict['ScoreMatching_base_annealing'] =  ScoreMatching_base_annealing
    model_dict['ScoreMatching_predict_SVM'] =  ScoreMatching_predict_SVM
    model_dict['ScoreMatching_predict_EE'] = ScoreMatching_predict_EE
    model_dict['SVM'] = SVM
    model_dict['ScoreMatching_knn'] = ScoreMatching_knn
    model_dict['ScoreMatching_nb_cosine'] =ScoreMatching_nb_cosine
    model_dict['ScoreMatching_discrete_sigma'] = ScoreMatching_discrete_sigma
    model_dict['ScoreMatching_norm'] = ScoreMatching_norm
    
    
    
    # Create dataframes to save the results
    aucroc_name = dir + str(seed) + "_AUCROC.csv"
    aucpr_name = dir + str(seed) + "_AUCPR.csv"
    f1_name = dir + str(seed) + "_AUCF1.csv"
    train_name = dir + str(seed) + "_TrainTime.csv"
    inference_name = dir + str(seed) + "_InferenceTime.csv"
    
    try:
        df_AUCROC = pd.read_csv(aucroc_name, index_col = 0) 
    except:
        df_AUCROC = pd.DataFrame(data=None)
    try:
        df_AUCPR = pd.read_csv(aucpr_name, index_col = 0)
    except:
        df_AUCPR = pd.DataFrame(data=None)
    try:
        df_F1 = pd.read_csv(f1_name, index_col = 0)
    except:
        df_F1 = pd.DataFrame(data=None)
    try:
        df_train = pd.read_csv(train_name, index_col = 0)
    except:
        df_train = pd.DataFrame(data=None)
    try:
        df_inference = pd.read_csv(inference_name, index_col = 0)
    except:
        df_inference = pd.DataFrame(data=None)

    list_of_dataset = [datagenerator.dataset_list_classical]
    #, datagenerator.dataset_list_cv, datagenerator.dataset_list_nlp]:
    # Get the datasets from ADBench
    for dataset_list in list_of_dataset: #, datagenerator.dataset_list_cv, datagenerator.dataset_list_nlp]:
        for dataset in dataset_list:
            '''
            la: ratio of labeled anomalies, from 0.0 to 1.0
            realistic_synthetic_mode: types of synthetic anomalies, can be local, global, dependency or cluster
            noise_type: inject data noises for testing model robustness, can be duplicated_anomalies, irrelevant_features or label_contamination
            '''
            print(dataset)
            # if dataset in df_AUCROC.index.values:
            #     continue
            # import the dataset
            datagenerator.dataset = dataset # specify the dataset name
            data = datagenerator.generator(scale=True,la=0.0, max_size=50000, skm_scaler="Standard", regular=True) # maximum of 50,000 data points are available
            
            if "unsup" in setting:
                X = data['X_test']
                y = data['y_test']
                
                indices = np.arange(len(X))
                subset = np.random.choice(indices, size = len(indices), replace=True)
                
                data = {}
                data['X_train'] = X[subset]
                data['y_train'] = y[subset]
                
                data['X_test'] = X
                data['y_test'] = y
            
            for name, clf in model_dict.items():
                # model initialization 
                if name != target_model:
                    continue
                
                elif name == 'ScoreMatching_visualize_all_metrics_dsm':
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    sigma_list = [1.0]#[0.01,0.05,0.1,0.2,0.3,0.5,0.7,1.0]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=i, dataset=dataset)
                                # training, for unsupervised models the y label will be discarded
                        start_time = time.time()
                        clf2 = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'])#, np.zeros_like(data['y_train']))
                        end_time = time.time(); time_fit = end_time - start_time 
                        start_time = time.time()
                        score = clf2.predict_score(data['X_test'])
                        
                        end_time = time.time(); time_inference = end_time - start_time
                        
                        indices = np.arange(len(data['y_test']))
                        p = low_density_anomalies(-score, len(indices[data['y_test']==1]))
                        f1_score = skm.f1_score(data['y_test'], p)
                        print('F1 score: ' + str(f1_score))

                        df_F1.loc[dataset, name] = f1_score
                        df_F1.to_csv(f1_name)

                        inds = np.where(np.isnan(score))
                        score[inds] = 0
            
                        result = utils.metric(y_true=data['y_test'], y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        f1_list.append(f1_score)
                        auc_roc_list.append(result['aucroc'])
                    
                elif name == "ScoreMatching_angle_from_mean":
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    sigma_list = ["exponential"]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=1.0, dataset=dataset)
                                # training, for unsupervised models the y label will be discarded
                        start_time = time.time()
                        clf2, result_dict = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'])#, np.zeros_like(data['y_train']))
                        end_time = time.time(); time_fit = end_time - start_time 
                        start_time = time.time()
                        score = clf2.predict_score(data['X_test'])
                        
                        end_time = time.time(); time_inference = end_time - start_time
                        
                        indices = np.arange(len(data['y_test']))
                        p = low_density_anomalies(-score, len(indices[data['y_test']==1]))
                        f1_score = skm.f1_score(data['y_test'], p)
                        print('F1 score: ' + str(f1_score))

                        df_F1.loc[dataset, name] = f1_score
                        df_F1.to_csv(f1_name)

                        inds = np.where(np.isnan(score))
                        score[inds] = 0
            
                        result = utils.metric(y_true=data['y_test'], y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        f1_list.append(f1_score)
                        auc_roc_list.append(result['aucroc'])
                    with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}.out", "a") as FILE:
                        FILE.write(f"Dataset: {dataset}\n")
                        FILE.write(f"Best f1: {max(f1_list)}\n")
                        FILE.write(f"Best auc: {max(auc_roc_list)}\n")
                        FILE.write(f"Annealing type  : {sigma_list}\n")
                        FILE.write(f"f1_list : {f1_list}\n")
                        FILE.write(f"auc_list: {auc_roc_list}\n")
                        FILE.write(f"best_sigma_f1 : {sigma_list[np.argmax(f1_list)]}\n")
                        FILE.write(f"best_sigma_auc: {sigma_list[np.argmax(auc_roc_list)]}\n")
                        FILE.write("\n")
                    with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}.csv", "a") as FILE:
                        FILE.write(f"{dataset},{result_dict['f1_best']},{result_dict['auc_best']},{result_dict['epoch_best']},{result_dict['f1_first']},{result_dict['auc_first']},{result_dict['epoch_first']}\n")
                elif name == "ScoreMatching_dsm":
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    sigma_list = [1.2]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=i, dataset=dataset)
                                # training, for unsupervised models the y label will be discarded
                        start_time = time.time()
                        clf2 = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'])#, np.zeros_like(data['y_train']))
                        end_time = time.time(); time_fit = end_time - start_time 
                        start_time = time.time()
                        score = clf2.predict_score(data['X_test'])
                        
                        end_time = time.time(); time_inference = end_time - start_time
                        
                        indices = np.arange(len(data['y_test']))
                        p = low_density_anomalies(-score, len(indices[data['y_test']==1]))
                        f1_score = skm.f1_score(data['y_test'], p)
                        print('F1 score: ' + str(f1_score))

                        df_F1.loc[dataset, name] = f1_score
                        df_F1.to_csv(f1_name)

                        inds = np.where(np.isnan(score))
                        score[inds] = 0
            
                        result = utils.metric(y_true=data['y_test'], y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        f1_list.append(f1_score)
                        auc_roc_list.append(result['aucroc'])
                
                elif name == "ScoreMatching_test_for_best_predict":
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    sigma_list = [1.0]#[0.01,0.05,0.1,0.2,0.3,0.5,0.7,1.0]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=i, dataset=dataset)
                                # training, for unsupervised models the y label will be discarded
                        start_time = time.time()
                        clf2 = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'])#, np.zeros_like(data['y_train']))
                        end_time = time.time(); time_fit = end_time - start_time 
                        start_time = time.time()
                        score = clf2.predict_score(data['X_test'])
                        
                        end_time = time.time(); time_inference = end_time - start_time
                        
                        indices = np.arange(len(data['y_test']))
                        p = low_density_anomalies(-score, len(indices[data['y_test']==1]))
                        f1_score = skm.f1_score(data['y_test'], p)
                        print('F1 score: ' + str(f1_score))

                        df_F1.loc[dataset, name] = f1_score
                        df_F1.to_csv(f1_name)

                        inds = np.where(np.isnan(score))
                        score[inds] = 0
            
                        result = utils.metric(y_true=data['y_test'], y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        f1_list.append(f1_score)
                        auc_roc_list.append(result['aucroc'])
                    
                        
                elif name == 'ScoreMatching_std_dispersion' or name == "ScoreMatching_scaler" or name == "ScoreMatching_X_test_as_metric" or name == "ScoreMatching_uniform_noise" or name == "ScoreMatching_low_vs_high" :
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    sigma_list = ["exponential"]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=1.7, dataset=dataset)
                                # training, for unsupervised models the y label will be discarded
                        start_time = time.time()
                        clf2, result_dict = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'],selection=args.selection)#, np.zeros_like(data['y_train']))
                        end_time = time.time(); time_fit = end_time - start_time 
                        start_time = time.time()
                        score = clf2.predict_score(data['X_test'])
                        end_time = time.time(); time_inference = end_time - start_time
                        indices = np.arange(len(data['y_test']))
                        p = low_density_anomalies(-score, len(indices[data['y_test']==1]))
                        f1_score = skm.f1_score(data['y_test'], p)
                        print('F1 score: ' + str(f1_score))

                        df_F1.loc[dataset, name] = f1_score
                        df_F1.to_csv(f1_name)

                        inds = np.where(np.isnan(score))
                        score[inds] = 0
            
                        result = utils.metric(y_true=data['y_test'], y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        f1_list.append(f1_score)
                        auc_roc_list.append(result['aucroc'])
                    with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}.out", "a") as FILE:
                        FILE.write(f"Dataset: {dataset}\n")
                        FILE.write(f"Best f1: {max(f1_list)}\n")
                        FILE.write(f"Best auc: {max(auc_roc_list)}\n")
                        FILE.write(f"Annealing type  : {sigma_list}\n")
                        FILE.write(f"f1_list : {f1_list}\n")
                        FILE.write(f"auc_list: {auc_roc_list}\n")
                        FILE.write(f"best_sigma_f1 : {sigma_list[np.argmax(f1_list)]}\n")
                        FILE.write(f"best_sigma_auc: {sigma_list[np.argmax(auc_roc_list)]}\n")
                        FILE.write("\n")
                    with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}_neighbor_last.csv", "a") as FILE:
                        #FILE.write(f"{dataset},{result_dict['f1']},{result_dict['auc']},{result_dict['epoch']}\n")
                        FILE.write(f"{dataset},{f1_list[-1]},{auc_roc_list[-1]}\n")
                    with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}_neighbor_best.csv", "a") as FILE:
                        FILE.write(f"{dataset},{result_dict['f1']},{result_dict['auc']},{result_dict['epoch']}\n")
                        # FILE.write(f"{dataset},{f1_list[-1]},{auc_roc_list[-1]}\n")
                elif name == "ScoreMatching_predict_SVM":
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    pr_list = []
                    sigma_list = [0.00001,0.7]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=1.2, dataset=dataset, nu=i)
                                # training, for unsupervised models the y label will be discarded
                        start_time = time.time()
                        clf2, result_dict = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'],selection=args.selection)
                        score = clf2.predict_score_output(data['X_test'])
                        indices = np.arange(len(data['y_test']))
                        p = low_density_anomalies(-score, len(indices[data['y_test']==1]))
                        f1_score = skm.f1_score(data['y_test'], p)
                        print('F1 score: ' + str(f1_score))

                        inds = np.where(np.isnan(score))
                        score[inds] = 0
            
                        result = utils.metric(y_true=data['y_test'], y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        auc_pr = skm.average_precision_score(data['y_test'], score)
                        f1_list.append(f1_score)
                        pr_list.append(auc_pr)
                        auc_roc_list.append(result['aucroc'])
                        with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}_{i}_last.csv", "a") as FILE:
                            #FILE.write(f"{dataset},{result_dict['f1']},{result_dict['auc']},{result_dict['epoch']}\n")
                            FILE.write(f"{dataset},{f1_list[-1]},{auc_roc_list[-1]},{pr_list[-1]}\n")
                        with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}_{i}_best.csv", "a") as FILE:
                            FILE.write(f"{dataset},{result_dict['f1']},{result_dict['auc']},{result_dict['pr']},{result_dict['epoch']}\n")
                            # FILE.write(f"{dataset},{f1_list[-1]},{auc_roc_list[-1]}\n")
                
                elif name == "SVM":
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    pr_list = []
                    sigma_list = [0.01]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=1.2, dataset=dataset, nu=i)
                                # training, for unsupervised models the y label will be discarded
                        clf2, result_dict = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'],selection=args.selection)

                elif name == "ScoreMatching_knn":
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    sigma_list = ["exponential"]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=1.0, dataset=dataset)
                                # training, for unsupervised models the y label will be discarded
                        start_time = time.time()
                        clf2, result_dict = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'],selection=args.selection)#, np.zeros_like(data['y_train']))
                        end_time = time.time(); time_fit = end_time - start_time 
                        start_time = time.time()
                        score = clf2.predict_score(data['X_test'])
                        end_time = time.time(); time_inference = end_time - start_time
                        indices = np.arange(len(data['y_test']))
                        p = low_density_anomalies(-score, len(indices[data['y_test']==1]))
                        f1_score = skm.f1_score(data['y_test'], p)
                        print('F1 score: ' + str(f1_score))

                        df_F1.loc[dataset, name] = f1_score
                        df_F1.to_csv(f1_name)

                        inds = np.where(np.isnan(score))
                        score[inds] = 0
            
                        result = utils.metric(y_true=data['y_test'], y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        f1_list.append(f1_score)
                        auc_roc_list.append(result['aucroc'])
                    # with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}.out", "a") as FILE:
                    #     FILE.write(f"Dataset: {dataset}\n")
                    #     FILE.write(f"Best f1: {max(f1_list)}\n")
                    #     FILE.write(f"Best auc: {max(auc_roc_list)}\n")
                    #     FILE.write(f"Annealing type  : {sigma_list}\n")
                    #     FILE.write(f"f1_list : {f1_list}\n")
                    #     FILE.write(f"auc_list: {auc_roc_list}\n")
                    #     FILE.write(f"best_sigma_f1 : {sigma_list[np.argmax(f1_list)]}\n")
                    #     FILE.write(f"best_sigma_auc: {sigma_list[np.argmax(auc_roc_list)]}\n")
                    #     FILE.write("\n")
                    # with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}.csv", "a") as FILE:
                    #     #FILE.write(f"{dataset},{result_dict['f1']},{result_dict['auc']},{result_dict['epoch']}\n")
                    #     FILE.write(f"{dataset},{f1_list[-1]},{auc_roc_list[-1]}\n")
                    # with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}_cos.csv", "a") as FILE:
                    #     FILE.write(f"{dataset},{result_dict['f1']},{result_dict['auc']},{result_dict['epoch']}\n")
                    #     # FILE.write(f"{dataset},{f1_list[-1]},{auc_roc_list[-1]}\n")
                elif name == "ScoreMatching_nb_cosine" or name == "ScoreMatching_discrete_sigma" or name == "ScoreMatching_neighbor_difference" or name == "ScoreMatching_base_annealing" or name == "ScoreMatching_norm":
                    if dataset != "11_donors" and name == "ScoreMatching_base_annealing":
                        continue
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    sigma_list = ["exponential"]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=1.7, dataset=dataset)
                                # training, for unsupervised models the y label will be discarded
                        start_time = time.time()
                        clf2, result_dict = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'],selection=args.selection)#, np.zeros_like(data['y_train']))
                        end_time = time.time(); time_fit = end_time - start_time 
                        start_time = time.time()
                        score = clf2.predict_score(data['X_test'])
                        end_time = time.time(); time_inference = end_time - start_time
                        indices = np.arange(len(data['y_test']))
                        p = low_density_anomalies(-score, len(indices[data['y_test']==1]))
                        f1_score = skm.f1_score(data['y_test'], p)
                        print('F1 score: ' + str(f1_score))

                        df_F1.loc[dataset, name] = f1_score
                        df_F1.to_csv(f1_name)

                        inds = np.where(np.isnan(score))
                        score[inds] = 0
            
                        result = utils.metric(y_true=data['y_test'], y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        f1_list.append(f1_score)
                        auc_roc_list.append(result['aucroc'])
                    with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}.out", "a") as FILE:
                        FILE.write(f"Dataset: {dataset}\n")
                        FILE.write(f"Best f1: {max(f1_list)}\n")
                        FILE.write(f"Best auc: {max(auc_roc_list)}\n")
                        FILE.write(f"Annealing type  : {sigma_list}\n")
                        FILE.write(f"f1_list : {f1_list}\n")
                        FILE.write(f"auc_list: {auc_roc_list}\n")
                        FILE.write(f"best_sigma_f1 : {sigma_list[np.argmax(f1_list)]}\n")
                        FILE.write(f"best_sigma_auc: {sigma_list[np.argmax(auc_roc_list)]}\n")
                        FILE.write("\n")
                    with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}_neighbor_last.csv", "a") as FILE:
                        #FILE.write(f"{dataset},{result_dict['f1']},{result_dict['auc']},{result_dict['epoch']}\n")
                        FILE.write(f"{dataset},{f1_list[-1]},{auc_roc_list[-1]}\n")
                    with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}_neighbor_best.csv", "a") as FILE:
                        FILE.write(f"{dataset},{result_dict['f1']},{result_dict['auc']},{result_dict['epoch']}\n")
                        # FILE.write(f"{dataset},{f1_list[-1]},{auc_roc_list[-1]}\n")
                            
                elif name == "ScoreMatching_predict_EE":
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    pr_list = []
                    sigma_list = [0.001,0.7]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=1.2, dataset=dataset, contamination=i)
                                # training, for unsupervised models the y label will be discarded
                        start_time = time.time()
                        clf2, result_dict = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'],selection=args.selection)
                        score = clf2.predict_score_output(data['X_test'])
                        indices = np.arange(len(data['y_test']))
                        p = low_density_anomalies(-score, len(indices[data['y_test']==1]))
                        f1_score = skm.f1_score(data['y_test'], p)
                        print('F1 score: ' + str(f1_score))

                        inds = np.where(np.isnan(score))
                        score[inds] = 0
            
                        result = utils.metric(y_true=data['y_test'], y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        auc_pr = skm.average_precision_score(data['y_test'], score)
                        f1_list.append(f1_score)
                        pr_list.append(auc_pr)
                        auc_roc_list.append(result['aucroc'])
                        with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}_{i}_last.csv", "a") as FILE:
                            #FILE.write(f"{dataset},{result_dict['f1']},{result_dict['auc']},{result_dict['epoch']}\n")
                            FILE.write(f"{dataset},{f1_list[-1]},{auc_roc_list[-1]},{pr_list[-1]}\n")
                        with open(f"/home/mila/z/zanj/today/SM/run_script/results/{name}_{i}_best.csv", "a") as FILE:
                            FILE.write(f"{dataset},{result_dict['f1']},{result_dict['auc']},{result_dict['pr']},{result_dict['epoch']}\n")
                            # FILE.write(f"{dataset},{f1_list[-1]},{auc_roc_list[-1]}\n")        
                else:
                    print(name)
                    f1_list = []
                    auc_roc_list = []
                    sigma_list = [0.7]
                    for i in sigma_list:
                        clf2 = clf(seed=seed, model_name=name,sigma=i, dataset=dataset,annealing_type=i)
                                # training, for unsupervised models the y label will be discarded
                        start_time = time.time()
                        clf2 = clf2.fit(data['X_train'],X_test=data['X_test'],Y_test=data['y_test'])#, np.zeros_like(data['y_train']))
                        end_time = time.time(); time_fit = end_time - start_time 
                        start_time = time.time()
                        score = clf2.predict_score(data['X_test'])
                        
                        end_time = time.time(); time_inference = end_time - start_time
                        
                        indices = np.arange(len(data['y_test']))
                        p = low_density_anomalies(-score, len(indices[data['y_test']==1]))
                        f1_score = skm.f1_score(data['y_test'], p)
                        print('F1 score: ' + str(f1_score))

                        df_F1.loc[dataset, name] = f1_score
                        df_F1.to_csv(f1_name)

                        inds = np.where(np.isnan(score))
                        score[inds] = 0
            
                        result = utils.metric(y_true=data['y_test'], y_score=score)
                        print('AUCROC: ' + str(result['aucroc']))
                        f1_list.append(f1_score)
                        auc_roc_list.append(result['aucroc'])
                    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Settings')
    parser.add_argument('--setting', type=str,
        default='semi', help='choice of experimental setting (semi or unsup)')
    parser.add_argument('--seed', type=int, 
        default=42, help='random seed')
    parser.add_argument('--model', type=str, 
        default='SM_dsm', help='name of model')
    parser.add_argument('--selection', type=str, 
        default='low', help='random, high or low')

    args = parser.parse_args()
    main(args)
