import torch

import numpy as np
from src.nnp import NNP, NNPInv
from appa import appa as appa
import matplotlib.pyplot as plt
import os
from skimage.draw import disk

from src.functs import read_image
from skimage.color import rgb2lab, gray2rgb
from src.flim_tools import my_patchify

import pandas as pd
import time

from matplotlib.widgets import Button
from dataclasses import dataclass
import tkinter as tk
from tkinter.simpledialog import askstring

from sklearn.metrics.pairwise import manhattan_distances, euclidean_distances, cosine_distances

from CONFIG import config

# from pyflim import layers
from skimage.filters import threshold_otsu


from scipy.stats import entropy

from sklearn.manifold import TSNE, MDS

from skimage import io, measure
def filter_component_by_area(saliency, area_range=[2500,10000]):
    sal = saliency
    # bin_sal = np.copy(sal)
    bin_sal = sal
    sal[bin_sal == 0] = 0
    
    sal_components_image = measure.label(bin_sal, background=0, connectivity=2)
    sal_nb_components = sal_components_image.max()
    
    bbs = []
    for c_ in range(1,sal_nb_components+1):
        area = len(sal_components_image[sal_components_image == c_])
        # print("area ", area)
        
        if (area < area_range[0] or area > area_range[1]):
            saliency[sal_components_image == c_] = 0



@dataclass
class SelectedPoint:
    x: float
    y: float
    label: str


def normalize_patch(in_patches, ref_vec):
    ret_patches = in_patches.copy()
    ret_patches = (ret_patches - ref_vec.mean(0))
    ret_patches /= (ref_vec.std(0) +0.001)

    return ret_patches

def inverse_min_max(in_vec, ref_vec):
    ret_vec = in_vec.copy()
    ret_vec = ret_vec*(ref_vec.max(0)-ref_vec.min(0) + 0.001)
    ret_vec = ret_vec + ref_vec.min(0)

    return ret_vec

def inverse_norm(in_vec, ref_vec):
    ret_vec = in_vec.copy()
    ret_vec = (ret_vec) * (ref_vec.std(0) +0.001)
    ret_vec = ret_vec + ref_vec.mean(0)

    return ret_vec


def my_dice(pred, gt):
    ab = np.count_nonzero(pred*gt)
    a  = np.count_nonzero(pred)
    b  = np.count_nonzero(gt)
    return 2*ab/(a+b)



class DiceLoss(torch.nn.Module):
    """Dice Loss PyTorch
        Created by: Zhang Shuai
        Email: shuaizzz666@gmail.com
        dice_loss = 1 - 2*p*t / (p^2 + t^2). p and t represent predict and target.
    Args:
        weight: An array of shape [C,]
        predict: A float32 tensor of shape [N, C, *], for Semantic segmentation task is [N, C, H, W]
        target: A int64 tensor of shape [N, *], for Semantic segmentation task is [N, H, W]
    Return:
        diceloss
    """
    def __init__(self, weight=None):
        super(DiceLoss, self).__init__()
        if weight is not None:
            weight = torch.Tensor(weight)
            self.weight = weight / torch.sum(weight) # Normalized weight
        self.smooth = 1e-5

    def forward(self, predict, target):
        N, C = predict.size()[:2]
        predict = predict.view(N, C, -1) # (N, C, *)
        target = target.view(N, 1, -1) # (N, 1, *)

        predict = torch.nn.functional.softmax(predict, dim=1) # (N, C, *) ==> (N, C, *)
        ## convert target(N, 1, *) into one hot vector (N, C, *)
        target_onehot = torch.zeros(predict.size()).cuda()  # (N, 1, *) ==> (N, C, *)
        target_onehot.scatter_(1, target, 1)  # (N, C, *)

        intersection = torch.sum(predict * target_onehot, dim=2)  # (N, C)
        union = torch.sum(predict.pow(2), dim=2) + torch.sum(target_onehot, dim=2)  # (N, C)
        ## p^2 + t^2 >= 2*p*t, target_onehot^2 == target_onehot
        dice_coef = (2 * intersection + self.smooth) / (union + self.smooth)  # (N, C)

        if hasattr(self, 'weight'):
            if self.weight.type() != predict.type():
                self.weight = self.weight.type_as(predict)
                dice_coef = dice_coef * self.weight * C  # (N, C)
        dice_loss = 1 - torch.mean(dice_coef)  # 1

        return dice_loss


def read_all_images(imlist, im_folder, gt_folder,use_lab=False):

    start = time.time()
    all_imgs = None
    all_limgs = None
    all_gtimg = None
    for i, iname in enumerate(imlist):
        basename = iname.split(".")[0]
        img = read_image(f"{im_folder}/{basename}.png")
        gt_i  = np.expand_dims(read_image(f"{gt_folder}/{basename}.png"), axis=0)
        if img.ndim == 3:
            lab_img = rgb2lab(img)
        else:
            #img = gray2rgb(img)
            lab_img = np.expand_dims(img.copy(), 2)


        img = np.expand_dims(img,0)
        lab_img = np.expand_dims(lab_img,0)

        if all_imgs is None:
            all_imgs = img
            all_limgs = lab_img
            all_gtimg = gt_i
        else:
            all_imgs = np.concatenate((all_imgs, img), axis=0)
            all_limgs = np.concatenate((all_limgs, lab_img), axis=0)

            all_gtimg = np.concatenate((all_gtimg, gt_i), axis=0)

        # if i >100:
            # break

    end = time.time()
    dur = end-start
    ratio=dur/i
    print(f"reading {dur:.3f} secs per {i} images {ratio:.3f} s/img")
    return all_imgs, all_limgs, all_gtimg


def get_best_act(all_imgs, all_limgs,imfolder,imlist, centers, mdata, sdata, k_size, n_filter, use_mean=False):

    c_size = centers.shape[1]
    c_size = int(c_size/(k_size*k_size))

    adjusted_c = centers/sdata
    bias = np.matmul(mdata.reshape(1,-1),adjusted_c.transpose())[0]
    # centers.shape, adjusted_c.shape, bias.shape

    u_centers = adjusted_c.reshape(n_filter,k_size,k_size,c_size)
    u_centers = torch.tensor(u_centers)
    u_centers = u_centers.permute(0,3,1,2)

    m = torch.nn.Conv2d(in_channels=c_size, out_channels=1, kernel_size=k_size, stride=1, bias=True, padding=0)
    m.weight = torch.nn.Parameter(u_centers)
    m.bias = torch.nn.Parameter(-torch.tensor(bias))
    
    m = m.cuda()


    best_act = None
    best_act_v = 1000
    best_i = None
    best_name = None
    best_vector= None
    start = time.time()
    # for i, iname in enumerate(imlist):
    for i, sample  in enumerate(zip(all_imgs, all_limgs)):
        with torch.no_grad():
            # img_raw = read_image(f"{imfolder}/{iname}.png")
            # img = rgb2lab(img_raw)
            img_raw, img = sample

            img_t = torch.tensor(img).unsqueeze(0).permute(0,3,1,2).cuda().double()
            res = m(img_t)
            res[res<=0]=0

            p_img = my_patchify(img, patch_shape=[k_size,k_size]).reshape(-1,c_size*k_size*k_size)
            p_img_n = (p_img-mdata)/(sdata+0.001)

            dists = manhattan_distances(p_img_n, centers)

            max_i = np.argmin(dists)
            v = dists[max_i, 0]
            # print(p_img_n.dtype, img.dtype, centers.dtype, mdata.dtype)
            # print(v, max_i, centers[0,:5], p_img_n[max_i, :5], mdata[:5], sdata[:5], p_img_n.mean(0)[:5])
            if best_act_v > v:
                best_act_v = v.item()
                best_act = res.clone()
                best_i = img_raw.copy()
                best_name = imlist[i]
                best_coord = max_i
                best_vector = p_img[best_coord]
            # break
            # if i>10:
                # break
    print(best_act_v)
    end = time.time()
    dur = end-start
    ratio=dur/i
    print(f"{dur:.3f} secs per {i} images {ratio:.3f} s/img")
    return best_act.detach().cpu().numpy()[0,0], best_i.copy(), best_name, best_coord, best_vector



def load_exp_nninv(exp_folder_nnp):


    patches     =  np.load(f"{exp_folder_nnp}/patches.npy")
    labels      =  np.load(f"{exp_folder_nnp}/label.npy")   

    nn_dict     = torch.load(f"{exp_folder_nnp}/nnp.pth")

    nn_inv_dict = torch.load(f"{exp_folder_nnp}/nnpinv.pth")

    appa_dict     = torch.load(f"{exp_folder_nnp}/appa.pth")

    appa_inv_dict = torch.load(f"{exp_folder_nnp}/nnpinv_appa.pth")


    return patches, labels, nn_dict, nn_inv_dict, appa_dict, appa_inv_dict

def maybe_resize(x, shape):
    if x.shape[-2:] != shape[-2:]:
        x = torch.nn.functional.interpolate(x, size=shape[-2:],
                        mode="bilinear", align_corners=True)
    return x



def get_best_coord_patches(patches, query):
    dists = manhattan_distances(query, patches)
    
    max_i = np.argmin(dists)

    return max_i


class PointExplorer:
    def __init__(self, dataset, exp_n, k_size=3, n_svox=25, split=1, use_appa=True, points=[], mark_norm=False,
                 use_patches=False, tune_filters=False, tune_bias=False, show_plots=True):
        self.dataset = dataset
        self.k_size  = k_size
        self.n_svox  = n_svox
        self.split   = split
        self.tune_filters=tune_filters
        self.tune_bias   =tune_bias
        self.use_patch = use_patches
        self.exp_n   = exp_n

        self.points = points

        self.use_appa=use_appa

        self.allimgs = None
        self.all_limgs = None
        self.nnp  = None
        self.inv_model = None
        self.x_emb_predic = None
        self.imfolder = None
        self.imlist = None
        self.z_patches = None

        self.labels = None

        self.selected_points = []
        self.kernel_labels = []
        self.selected_centers = []
        self.raw_coords = []

        self.torch_img_model = None
        self.torch_dbm_model = None
        self.torch_img_dec = None
        self.dbm_nd = None
        self.dbm_2d = None
        self.prev_wrong_mask = None
        self.models = {"layer_2":[None, None, None], #img, dbm, #dec
                       "layer_3":[None, None, None]}
        

        self.mark_norm=mark_norm

        # self.fig  = plt.figure(figsize=(20,7))
        # self.fig2 = plt.figure(figsize=(20,7))
        Npoints = len(self.points)
        self.fig, self.axs_act = plt.subplots(Npoints, (Npoints+1), figsize=(4*(Npoints+1),4*(Npoints)), constrained_layout=True)
        # gs = self.fig.add_gridspec(Npoints,Npoints)

        self.fig2, self.axs2 = plt.subplots(Npoints, 6, figsize=(3*6, 3*Npoints), constrained_layout=True)
        # gs2 = self.fig2.add_gridspec(3,Npoints)
        self.axs_dbm  = self.axs2.T[0]
        self.axs_maxa_o = self.axs2.T[1]
        self.axs_maxa_d = self.axs2.T[2]
        self.axs_sepd_l2 = self.axs2.T[3]
        self.axs_sepd_l3 = self.axs2.T[4]
        self.axs_maxa_b = self.axs2.T[5]


        if self.tune_filters or self.tune_bias:
            self.fig3, self.axs_loss = plt.subplots(3,Npoints, figsize=(4*Npoints,4), constrained_layout=True)
        
        self.prepare_data()
        print("prepare data - done")

        if len(self.points)>0:
            for p_count, p in enumerate(self.points):
                self.kernel_labels.append(p[2])
                self.selected_points.append(SelectedPoint(x=p[0], y=p[1], label=p[2]))

                click_nd = self.inv_model.predict(np.array([p[0],p[1]]).reshape(1,2))
                center   = inverse_min_max(click_nd ,self.z_patches)

                if use_patches:
                    best_a, best_I, b_name, best_coord, best_vector = get_best_act(self.allimgs, self.all_limgs,self.imfolder, self.imlist, center, self.mdata, self.sdata, self.k_size, 1)
                    print("patches", b_name,[int(best_coord/best_I.shape[1]), best_coord%best_I.shape[1]])
                    self.selected_centers.append(best_vector.reshape(1,-1).copy())
                    best_coord_patches = get_best_coord_patches(self.patches, best_vector.reshape(1,-1))
                    self.raw_coords.append(best_coord_patches)
                else:  
                    self.selected_centers.append(inverse_norm(center, self.patches))



                self.axs_act[p_count][0].scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=self.labels, cmap='tab10', vmin=1, vmax=10, alpha=1.0, s=1.0)

   
                self.update(p_count)

                self.run_model(p_count)

                self.axs_dbm[p_count].set_xlabel(f"P_dsc:{self.patch_dice:.3f} I_dsc:{self.img_dice_l1:.3f}")

                self.axs_sepd_l2[p_count].set_xlabel(f"dsc:{self.img_dice_l2:.3f}")
                self.axs_sepd_l3[p_count].set_xlabel(f"dsc:{self.img_dice_l3:.3f}")

                for _,p in enumerate(self.selected_points):
                    self.axs_act[p_count][0].scatter(
                            p.x, p.y, color="black", s=40, marker="*", #zonder=5
                    )
                    self.axs_dbm[p_count].scatter(
                            p.x, p.y, color="black", s=40, marker="*", #zonder=5
                    )
                    self.axs_maxa_o[p_count].scatter(
                            p.x, p.y, color="black", s=40, marker="*", #zonder=5
                    )
                    self.axs_maxa_d[p_count].scatter(
                                                p.x, p.y, color="black", s=40, marker="*", #zonder=5
                                        )
                    self.axs_maxa_b[p_count].scatter(
                                                p.x, p.y, color="black", s=40, marker="*", #zonder=5
                                        )
                # break
            self.conf_plt()
            if show_plots:
                plt.show()
            self.save_figs()
        else:
            print("No points!")



    def save_figs(self):

        posfix = f"e:{self.exp_n}_mbn:{self.mark_norm}_patch:{self.use_patch}_tune_b:{self.tune_bias}_tune_f:{self.tune_filters}.png"

        prefix = f"ind_comparison/{self.dataset}"

        if not os.path.exists(prefix):
            os.makedirs(prefix)

        self.fig.savefig(f"{prefix}/act_{posfix}")
        self.fig2.savefig(f"{prefix}/el_{posfix}")
        if self.tune_filters or self.tune_bias:
            self.fig3.savefig(f"{prefix}/loss_{posfix}")
            
                
    def conf_plt(self):

        for ax_x in self.axs_act:
            for ax in ax_x:
                ax.set_box_aspect(1)
                ax.set_xticks([])
                ax.set_yticks([])

        for ax_x in self.axs2:
                    for ax in ax_x:
                        ax.set_box_aspect(1)
                        ax.set_xticks([])
                        ax.set_yticks([])

        for p_count in range(len(self.axs_dbm)):
            self.axs2[0][p_count].set_title(f"Click {p_count}")
            self.axs_act[p_count][0].set_ylabel(f"Click {p_count}")

        self.axs_dbm[0].set_ylabel("DBM")
        self.axs_maxa_o[0].set_ylabel("max. act.")
        self.axs_maxa_d[0].set_ylabel("max. act.")
        self.axs_maxa_b[0].set_ylabel("max. act.")
        self.axs_sepd_l2[0].set_ylabel("t-sne l2")
        self.axs_sepd_l3[0].set_ylabel("t-sne l3")

        self.fig.suptitle("filter specificity (spec.), major class entropy (mce), activation entropy (ae)")

        self.fig2.suptitle("patch dice score (p_dsc) and Images dice score (I_dsc)")
            
    
    def prepare_data(self):
        exp_folder_nnp = f"exps_nni/{self.dataset}/s_{self.split}/n_{self.n_svox}/k_{self.k_size}"

        configd = config[self.dataset]

        split_dir = configd["split_dir"]
        validation_file = f"{split_dir}/val1.csv"
        basename_list_val = list(pd.read_csv(validation_file, header=None)[0])
        basename_list_val = [i.replace('images/', '').replace('.png', '') for i in basename_list_val]


        orig_dir = configd["orig_dir"]
        self.imfolder = f"{orig_dir}"
        self.imlist = basename_list_val
        self.gt_folder = configd["label_dir"]


        self.allimgs, self.all_limgs, self.gt_imgs = read_all_images(self.imlist, self.imfolder, self.gt_folder)

        self.patches, self.labels, nn_dict, nn_inv_dict, appa_dict, appa_inv_dict = load_exp_nninv(exp_folder_nnp)

        self.patches_l2 = np.load(f"s_patches/{self.dataset}/s_{self.split}/n_{self.n_svox}/k_{self.k_size}/not_norm_patches_l2.npy")
        self.patches_l3 = np.load(f"s_patches/{self.dataset}/s_{self.split}/n_{self.n_svox}/k_{self.k_size}/not_norm_patches_l3.npy")

        self.mdata = self.patches.mean(0)
        self.sdata = self.patches.std(0)

        if self.use_appa:
            self.p_model  = appa.APPA(self.patches.shape[1],2)
            self.inv_model = NNPInv(2, self.patches.shape[1])

            self.p_model._model.load_state_dict(appa_dict)
            self.inv_model.load_state_dict(appa_inv_dict)
        
        else:
            # self.p_model = NNP(self.patches.shape[1],2)
            self.inv_model = NNPInv(2, self.patches.shape[1])

            self.p_model.load_state_dict(nn_dict)
            self.inv_model.load_state_dict(nn_inv_dict)

        # plot proj

        self.z_patches = normalize_patch(self.patches, self.patches)

        self.x_emb_predic   = self.p_model.predict_no_grad(self.z_patches).detach().numpy()

        # self.ax_proj.scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=self.labels, cmap='tab10', vmin=1, vmax=10, alpha=1.0, s=3, picker=True)


        Nmesh = 100
        incr = 1/Nmesh
        s_x = np.linspace(0, 1-incr, Nmesh) + incr/2
        s_y = np.linspace(0, 1-incr, Nmesh) + incr/2
        # full coordinate arrays
        self.xx, self.yy = np.meshgrid(s_x, s_y)
        self.dbm_nd = torch.zeros((1,Nmesh, Nmesh, self.z_patches.shape[1]))

        self.mesh_2d = np.concatenate((self.xx.reshape(Nmesh,Nmesh,1), self.yy.reshape(Nmesh,Nmesh,1)), axis=2)

        # print(self.mesh_2d)
        for i in range(0,Nmesh):
            for j in range(0,Nmesh):
                x,y = self.mesh_2d[i,j]
                # print(x,y)

                click_2d = np.array([x,y]).reshape(1,2)
                click_nd = self.inv_model.predict(click_2d)
                z_click_nd = inverse_min_max(click_nd ,self.z_patches)
                # if self.use_patch:
                z_click_nd = inverse_norm(z_click_nd, self.patches)
                self.dbm_nd[0,i,j,:] = torch.tensor(z_click_nd[0,:]) #todo: otimizar isso, conversao torch-np-torch
            # break

        self.dbm_nd = self.dbm_nd.permute(0,3,1,2).float().cuda()

        self.patch_1cycle = self.inv_model.predict(self.x_emb_predic)
        self.patch_1cycle = inverse_min_max(self.patch_1cycle ,self.z_patches)
        self.patch_1cycle = inverse_norm(self.patch_1cycle, self.patches)


    def tune_model(self, p_count, layer=1):
        print("starting tune!", layer)

        if self.tune_filters==False and self.tune_bias == False:
            print("RETURNED BIAS")
            return

        self.torch_img_model.cuda()
        self.torch_img_dec.cuda()
        
        if layer==1:
            img_model, dbm_model, torch_img_dec = self.torch_img_model, self.torch_dbm_model, self.torch_img_dec
            input_patch = self.patch_1cycle
            # inp = torch.tensor(np.expand_dims(np.expand_dims(input_patch, 2),3)).float()
            inp = torch.tensor(input_patch.reshape(self.Npatches,3,3,self.c_size)).permute(0,3,1,2).float().cuda()
        else:
            if layer==2:
                input_patch = self.patches_l2
                inp = torch.tensor(input_patch.reshape(self.Npatches,5,5,self.c_size)).permute(0,3,1,2).float().cuda()
            else:
                input_patch = self.patches_l3
                inp = torch.tensor(input_patch.reshape(self.Npatches,9,9,self.c_size)).permute(0,3,1,2).float().cuda()
            img_model, dbm_model, torch_img_dec = self.models[f"layer_{layer}"]

            print("pre l1", inp.shape)

            inp = self.torch_img_model(inp)
            inp = torch.relu(inp)

            print("pos l1", inp.shape)

            if layer==3:
                self.models["layer_2"][0].cuda()    
                inp = self.models["layer_2"][0](inp)
                inp = torch.relu(inp)
                print("pos conv l2", inp.shape)
                
                inp = torch.nn.functional.avg_pool2d(inp, kernel_size=3, stride=2, padding=0)
                
                print("pos pool l2", inp.shape)
                inp = maybe_resize(inp, (3,3))
                print("pos resize", inp.shape)
                self.models["layer_2"][0].cpu()
                                


        print("inp.shape", inp.shape)

        img_model.cuda()
        torch_img_dec.cuda()

        img_model.weight.requires_grad = self.tune_filters
        img_model.bias.requires_grad = self.tune_bias

        t_label = torch.tensor(self.labels.ravel()-1).float()

        i_dsc=0
        if layer==1:
            tmp = self.torch_img_model(inp)
            tmp = torch.relu(tmp)
            tmp = self.torch_img_dec(tmp)
            dec_p = tmp.squeeze(-1).squeeze(-1)
            dec_bin = torch.nn.functional.softmax(dec_p, dim=1)
            dec_bin = dec_bin.argmax(axis=1).detach().cpu().numpy()
            i_dsc = my_dice(dec_bin.ravel(), self.labels.ravel()-1)

        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, img_model.parameters()),
            lr=1.2
        )
        epochs=50
        c_weight = torch.tensor([0.1, 1.0])
        sample_weight = torch.where(
            t_label == 1,
            c_weight[1],
            c_weight[0]
        )
        criterion = DiceLoss(weight=c_weight)

        train_ds = torch.utils.data.TensorDataset(inp, t_label)
        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=4098, shuffle=False)

        for p in torch_img_dec.parameters():
            p.requires_grad = False

        tr_loss = []
        acc_log = []

        img_model.train()
        for epoch in range(epochs):

            all_preds = None
            all_labels = None
            running_loss = 0.0
            for i, data in enumerate(train_dl, 0):
                inputs, labels = data

                optimizer.zero_grad()

                tmp = img_model(inputs.cuda())
                tmp = torch.relu(tmp)
                # if layer>2:
                #     tmp = torch.nn.functional.avg_pool2d(tmp, kernel_size=3, stride=2, padding=0)

                #     tmp = maybe_resize(tmp, (1,1))

                tmp = torch_img_dec(tmp)
                dec_p = tmp.squeeze(-1).squeeze(-1)
                dec_bin = dec_p.clone()
                
    
                loss = criterion(dec_p, labels.int().cuda()) #cross entropy

                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                
                dec_bin = torch.nn.functional.softmax(dec_bin, dim=1)
                dec_bin = dec_bin.argmax(axis=1)

                
                if all_preds is None:
                    all_preds  = dec_bin.detach().cpu().numpy().ravel()
                    all_labels =  labels.detach().numpy().ravel()
                else:
                    all_preds = np.concatenate((all_preds,dec_bin.detach().cpu().numpy().ravel()))
                    all_labels = np.concatenate((all_labels, labels.detach().numpy().ravel()))
            tr_loss.append(running_loss/len(train_ds))
            running_dsc = my_dice(all_preds, all_labels)
            acc_log.append(running_dsc)
            # todo early stopping
            # break
        
        co,ci,k,_ = img_model.weight.shape
        co,a,_,_  = dbm_model.weight.shape

        with torch.no_grad():
            # new_weight = (
            #     dbm_model.weight
            #     .permute(0,2,3,1)
            #     .reshape((co,k,k,ci))
            #     .permute(0,3,1,2)
            # )
            new_weight = (
                img_model.weight
                .permute(0,2,3,1)
                .reshape(co,a,1,1)
            )
            
            dbm_model.weight.copy_(new_weight)
            dbm_model.bias.copy_(img_model.bias.reshape(dbm_model.bias.shape))

        self.axs_loss[layer-1][p_count].plot(tr_loss)
        ax_acc = self.axs_loss[layer-1][p_count].twinx()
        ax_acc.plot(acc_log, c='orange')

        self.axs_loss[layer-1][p_count].set_ylabel("loss")
        ax_acc.set_ylabel("dsc", color="orange")

        ax_acc.set_title(f"i f dice: {i_dsc:.3f} x {running_dsc:.3f}")
        self.torch_img_model.cpu()
        self.torch_img_dec.cpu()
        img_model.cpu()
        torch_img_dec.cpu()
        img_model.eval()
        img_model.weight.requires_grad = False
        img_model.bias.requires_grad = False

    def create_and_tune_l(self, p_count, layer=2):
        print("create and tune", p_count, layer)
        temp_selected_centers = []

        patches_dict = {"1":self.patches, 
                        "2":self.patches_l2,
                        "3":self.patches_l3}

        if layer ==1:
            all_candidates = self.patches

        if layer > 1:
            tpatches = patches_dict[f"{layer}"]
            print("tpaches", tpatches.shape, self.Npatches, self.c_size)
            k_size = tpatches.shape[1]/(self.c_size)
            k_size = int(np.sqrt(k_size))
            print("K SIZEEE", k_size)
            r_patches = torch.tensor(tpatches.reshape(self.Npatches, k_size, k_size, self.c_size)).permute(0,3,1,2)

            print("acts2 before", tpatches.shape)

            act2 = self.torch_img_model(r_patches.float())
            act2[act2<0] = 0

            act2 = act2.detach()

            all_candidates = act2.numpy().reshape(self.Npatches,-1)

            print("acts2 after", act2.shape)


        if layer == 3:
            #todo stride

            # tpatches = patches_dict[f"{l}"]
            # k_size = tpatches.shape[1]/(self.Npatches*self.c_size)
            # k_size = int(np.sqrt(k_size))
            # print("K SIZEEE2", k_size) #81

            # r_patches = torch.tensor(tpatches.reshape(self.Npatches, k_size, k_size, self.c_size)).permute(0,3,1,2)
            
            
            # act3 = self.torch_img_model(r_patches.float())
            # act3[act3<0] = 0
            # print("acts3 ", act3.shape)

            act3 = self.models["layer_2"][0](act2.float())
            act3[act3<0] = 0
            print("acts3 before stride", act3.shape)

            #strideeeee

            act3 = torch.nn.functional.avg_pool2d(act3, kernel_size=3, stride=2, padding=0)
            print("acts3 after stride", act3.shape)

            act3 = maybe_resize(act3, (3,3))
            print("acts3 after resize", act3.shape)
            
            act3 = act3.detach().numpy().reshape(self.Npatches,-1)

            all_candidates = act3


                                
        for i in range(p_count+1):
            temp_selected_centers.append(all_candidates[self.raw_coords[p_count]].reshape(1,-1).copy())

        #daqui tudo eh igual!
        centers_layer = np.array(temp_selected_centers)[:,0,:]

        print("centers_layer", centers_layer.shape)
        if self.mark_norm:
            print("Sem mark norm")
            exit()


        f_size     = centers_layer.shape[1]
        self.Npatches   = all_candidates.shape[0]
        c_size     = all_candidates.shape[1]
        tmp_c_size     = int(c_size/(self.k_size*self.k_size))
        o_size = centers_layer.shape[0]

        use_mean = all_candidates.mean(0).reshape(1,-1)
        use_std  = all_candidates.std(0).reshape(1,-1)

        kernels_dbm = (centers_layer - use_mean)/(use_std*use_std+1e-8)
        bias_dbm    = np.matmul(use_mean, kernels_dbm.T)[0] + 0.001
        # if self.tune_filters or self.tune_bias and p_count==0:
        #     kernels_dbm /= np.linalg.norm(kernels_dbm, axis=1).reshape(-1,1)
        kernels_img = kernels_dbm.copy()
        bias_img    = bias_dbm.copy()


        torch_img_model, torch_dbm_model, torch_img_dec = self.models[f"layer_{layer}"]


        # if self.models[f"layer_{layer}"][0] is not None:
        #     del self.models[f"layer_{layer}"][0]
        #     del self.models[f"layer_{layer}"][1]
        #     del self.models[f"layer_{layer}"][2]

        torch_img_model = torch.nn.Conv2d(in_channels=tmp_c_size, out_channels=o_size, kernel_size=self.k_size, stride=1, bias=True, padding=0)
        torch_img_dec = torch.nn.Conv2d(in_channels=o_size, out_channels=2, kernel_size=1, stride=1, bias=False, padding=0)
        torch_dbm_model = torch.nn.Conv2d(in_channels=centers_layer.shape[1], out_channels=o_size, kernel_size=1, stride=1, bias=True, padding=0)


        kernels_dbm = kernels_dbm.reshape(o_size,1,1,f_size).copy()
        kernels_dbm = torch.tensor(kernels_dbm).permute(0,3,1,2)

        kernels_img = kernels_img.reshape(o_size,self.k_size,self.k_size,tmp_c_size)
        kernels_img = torch.tensor(kernels_img).permute(0,3,1,2)


        torch_img_model.weight = torch.nn.Parameter(kernels_img.float())
        torch_img_model.bias = torch.nn.Parameter(-torch.tensor(bias_img).float())

        torch_dbm_model.weight = torch.nn.Parameter(kernels_dbm.float())
        torch_dbm_model.bias = torch.nn.Parameter(-torch.tensor(bias_dbm).float())

        print("weights", torch_dbm_model.weight.shape, torch_img_model.weight.shape) 


        labels = []
        for l in self.kernel_labels:
            # l = self.markers[i][2]
            if l>0:
                l= [0,1]
            else:
                l= [1,0]
            labels.append(l)

        labels = np.array(labels).transpose()
        dec_weights = torch.nn.Parameter(torch.tensor(labels).reshape(2,o_size,1,1).float())
        
        torch_img_dec.weight = torch.nn.Parameter(dec_weights)


        self.models[f"layer_{layer}"] = torch_img_model, torch_dbm_model, torch_img_dec

        self.tune_model(p_count, layer=layer)
        #PAREI AQUI! antes de continuar veja se funcionou o refuge e gbm2d


    def create_and_tune(self, p_count, layer=1):
        #################################################
        

        centers_array = np.array(self.selected_centers)[:,0,:]

        if self.mark_norm:
            if len(self.selected_centers)==1:
                tmean = np.zeros((1,centers_array.shape[1]))
                tstd  = np.ones((1,centers_array.shape[1]))
                # tmean = centers_array.mean(0).reshape(1,-1)
                # tstd  = centers_array.std(0).reshape(1,-1)
            else:
                tmean = centers_array.mean(0).reshape(1,-1)
                tstd  = centers_array.std(0).reshape(1,-1)

            tmp_center = (centers_array-tmean)/(tstd*tstd+1e-8)

            bias       = np.matmul(tmean, tmp_center.transpose())

        else:
            tmp_center = normalize_patch(centers_array, self.patches)


        #################################################### creating models

        f_size     = centers_array.shape[1]
        self.Npatches   = self.patches.shape[0]
        c_size     = self.patches.shape[1]
        self.c_size     = int(c_size/(self.k_size*self.k_size))
        o_size = centers_array.shape[0]
        # o_size = p_count+1

        print("f c o p k", f_size, self.c_size, o_size, self.patches.shape[1], self.k_size)

        if self.mark_norm:
            use_mean = tmean
            use_std  = tstd
        else:
            use_mean = self.mdata.reshape(1,-1)
            use_std  = self.sdata.reshape(1,-1)

        kernels_dbm = (centers_array - use_mean)/(use_std*use_std+1e-8)
        bias_dbm    = np.matmul(use_mean, kernels_dbm.T)[0] + 0.001
        # if self.tune_filters or self.tune_bias and p_count==0:
        #     kernels_dbm /= np.linalg.norm(kernels_dbm, axis=1).reshape(-1,1)
        kernels_img = kernels_dbm.copy()
        bias_img    = bias_dbm.copy()

        print("kernels dbm", kernels_dbm.shape, bias_dbm.shape)

        # there is difference for mark_norm?
        if self.torch_img_model is not None:
            del self.torch_img_model
            del self.torch_dbm_model
            del self.torch_img_dec
                    
        self.torch_img_model = torch.nn.Conv2d(in_channels=self.c_size, out_channels=o_size, kernel_size=self.k_size, stride=1, bias=True, padding=0)
        self.torch_img_dec = torch.nn.Conv2d(in_channels=o_size, out_channels=2, kernel_size=1, stride=1, bias=False, padding=0)
        self.torch_dbm_model = torch.nn.Conv2d(in_channels=centers_array.shape[1], out_channels=o_size, kernel_size=1, stride=1, bias=True, padding=0)


        kernels_dbm = kernels_dbm.reshape(o_size,1,1,f_size).copy()
        kernels_dbm = torch.tensor(kernels_dbm).permute(0,3,1,2)

        kernels_img = kernels_img.reshape(o_size,self.k_size,self.k_size,self.c_size)
        kernels_img = torch.tensor(kernels_img).permute(0,3,1,2)


        self.torch_img_model.weight = torch.nn.Parameter(kernels_img.float())
        self.torch_img_model.bias = torch.nn.Parameter(-torch.tensor(bias_img).float())

        self.torch_dbm_model.weight = torch.nn.Parameter(kernels_dbm.float())
        self.torch_dbm_model.bias = torch.nn.Parameter(-torch.tensor(bias_dbm).float())

        print("weights", self.torch_dbm_model.weight.shape, self.torch_img_model.weight.shape) #1,9,1,1 x 1,1,3,3


        labels = []
        for l in self.kernel_labels:
            # l = self.markers[i][2]
            if l>0:
                l= [0,1]
            else:
                l= [1,0]
            labels.append(l)
        labels = np.array(labels).transpose()
        dec_weights = torch.nn.Parameter(torch.tensor(labels).reshape(2,o_size,1,1).float())
        
        self.torch_img_dec.weight = torch.nn.Parameter(dec_weights)

        self.tune_model(p_count, layer=1)

    def update(self,p_count):
        print("Update for points:")

        for i, p in enumerate(self.selected_points, start=1):
            print(
                f"{i}: x={p.x:.3f}, "
                f"y={p.y:.3f}, "
                f"label='{p.label}'"
            )

        self.create_and_tune(p_count, layer=1)

        self.create_and_tune_l(p_count, layer=2)
        self.create_and_tune_l(p_count, layer=3)

        r_patches2 = torch.tensor(self.patches_l2.reshape(self.Npatches, 5, 5, self.c_size)).permute(0,3,1,2)
        r_patches3 = torch.tensor(self.patches_l3.reshape(self.Npatches, 9, 9, self.c_size)).permute(0,3,1,2)


        print("ACTS2222222.shape", r_patches2.shape)
        act2 = self.torch_img_model(r_patches2.float())
        act2[act2<0] = 0
        print("ACTS2222222.shape", act2.shape)

        act3 = self.torch_img_model(r_patches3.float())
        act3[act3<0] = 0

        print("ACTS3333333333.shape", act3.shape)
        act3 = self.models["layer_2"][0](act3)
        act3[act3<0] = 0
        print("ACTS3333333333.shape", act3.shape)
        act3 = torch.nn.functional.avg_pool2d(act3, kernel_size=3, stride=2, padding=0)

        print("ACTS3333333333.shape", act3.shape)

        act2 = act2.detach().numpy().reshape(self.Npatches,-1)
        act3 = act3.detach().numpy().reshape(self.Npatches,-1)

        print("tsne")
        x_embedded_l2 = TSNE(n_components=2, learning_rate='auto',init='random',
                                    perplexity=20, random_state=42).fit_transform(act2)
        x_embedded_l3 = TSNE(n_components=2, learning_rate='auto',init='random',
                                            perplexity=20, random_state=42).fit_transform(act3)
        print("done tsne")

        self.axs_sepd_l2[p_count].scatter(x_embedded_l2[:,0],x_embedded_l2[:,1], c=self.labels, cmap='tab10', alpha=1.0, s=1, vmin=1, vmax=10)

        self.axs_sepd_l3[p_count].scatter(x_embedded_l3[:,0],x_embedded_l3[:,1], c=self.labels, cmap='tab10', alpha=1.0, s=1, vmin=1, vmax=10)


        self.torch_dbm_model.cuda()
        self.torch_dbm_model.eval()
        self.torch_img_dec.cuda()
        self.torch_img_dec.eval()

        #predict patches
        # inp = torch.tensor(np.expand_dims(np.expand_dims(self.patches, 2),3)).float()
        inp = torch.tensor(np.expand_dims(np.expand_dims(self.patch_1cycle, 2),3)).float()
        print("imp shape", inp.shape)
        acts = self.torch_dbm_model(inp.cuda())
        acts = torch.relu(acts)

        tmp = self.torch_img_dec(acts)
        tmp = tmp.squeeze(-1).squeeze(-1)

        tmp = torch.nn.functional.softmax(tmp, dim=1)
        dec_p = tmp.argmax(axis=1).detach().cpu().numpy()

        print("decp_p.shape", dec_p.shape)

        # dbm - 
        tmp = self.torch_dbm_model(self.dbm_nd)
        tmp[tmp<0]=0 #RELU
        tmp = self.torch_img_dec(tmp)
        # tmp[tmp<0]=0 #RELU
        tmp = torch.nn.functional.softmax(tmp, dim=1)
        print("tmp.shape", tmp.shape)
        tmp = tmp.argmax(axis=1)
        print("tmp.shape", tmp.shape)
        dec_dbm = tmp.detach().cpu().numpy()[0]
        mask = dec_dbm>0.0
        #IMPORTANTE: USAR O MESMO THOLD CASO CONTRARIO NAO VAI BATER COM OS PATCHES
        dec_dbm[mask==False] = 0.0
        dec_dbm[mask==True] = 1.0

        print("dec_dbm.shape", dec_dbm.shape)

        # emin = self.mesh_2d.min() - 0.00
        # emax = self.mesh_2d.max() - 0.00
        emin=0
        emax=1.0


        self.axs_dbm[p_count].imshow(dec_dbm, cmap="tab10", extent=[emin, emax, emin, emax], origin='lower', alpha=0.2, vmax=9, vmin=0)

        t_label = self.labels.ravel()-1

        wrong_mask = dec_p!=t_label
        corr_mask  = wrong_mask==False


        if self.prev_wrong_mask is None:
            c_emb = self.x_emb_predic[wrong_mask==False]
            w_emb = self.x_emb_predic[wrong_mask]
            self.axs_dbm[p_count].scatter(c_emb[:,0],c_emb[:,1], c=self.labels[wrong_mask==False], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10)
            self.axs_dbm[p_count].scatter(w_emb[:,0],w_emb[:,1], c=self.labels[wrong_mask], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10, edgecolor="black")
        else:
            now_corr_mask   = self.prev_wrong_mask*(wrong_mask==False)
            now_wrong_mask  = (self.prev_wrong_mask==False)*(wrong_mask) 

            wrong_wrong_m   = self.prev_wrong_mask*wrong_mask

            corr_corr_m     = (self.prev_wrong_mask==False) * (wrong_mask==False)

            nc_emb = self.x_emb_predic[now_corr_mask]
            nw_emb = self.x_emb_predic[now_wrong_mask]
            c_emb = self.x_emb_predic[corr_corr_m]
            w_emb = self.x_emb_predic[wrong_wrong_m]


            self.axs_dbm[p_count].scatter(c_emb[:,0],c_emb[:,1], c=self.labels[corr_corr_m], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10)
            self.axs_dbm[p_count].scatter(w_emb[:,0],w_emb[:,1], c=self.labels[wrong_wrong_m], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10, edgecolor="black")

            self.axs_dbm[p_count].scatter(nw_emb[:,0],nw_emb[:,1], c=self.labels[now_wrong_mask], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10, edgecolor="red")
            self.axs_dbm[p_count].scatter(nc_emb[:,0],nc_emb[:,1], c=self.labels[now_corr_mask], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10, edgecolor="green")

            print(f"total: {np.count_nonzero(now_corr_mask)+np.count_nonzero(now_wrong_mask)+np.count_nonzero(wrong_wrong_m)+np.count_nonzero(corr_corr_m)}")
                        

        self.prev_wrong_mask = wrong_mask.copy()

        # self.axs_dbm[p_count].scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=self.labels, cmap='tab10', alpha=0.7, s=3, vmin=1, vmax=10)
        
        # self.axs_dbm[p_count].scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=dec_p, cmap='tab10', alpha=1.0, s=1, vmin=1, vmax=10)

        dice = my_dice(dec_p,t_label)

        self.patch_dice = dice

        acts = acts.squeeze(-1).squeeze(-1).detach().cpu().numpy()

        # update activation map
        filter_classes = []
        for i, c in enumerate(self.selected_centers):
            self.axs_act[p_count, i+1].scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=acts[:,i], cmap='magma', alpha=1.0, s=1)

            spec, fclass, mce, act_e  = self.get_filter_spec(self.labels.ravel(),acts[:,i])

            self.axs_act[p_count, i+1].set_xlabel(f"spec {spec:.3f} - {fclass-1} mce:{mce:.2f} ae:{act_e:.2f}")

            filter_classes.append(fclass)


        ##### update max activation
        print("FILTER CLASS", self.kernel_labels, filter_classes)
        max_a, max_c = self.get_filters_max_act(acts, self.kernel_labels)
        norm_max_a = max_a/max_a.max()

        np_klabel = np.array(self.kernel_labels)

        if not 0 in self.kernel_labels:
            max_a = np.max(acts, axis=1)
            norm_max_a = max_a/max_a.max()
            diff_win = norm_max_a
        elif not 1 in self.kernel_labels:
            max_a = np.max(acts, axis=1)
            norm_max_a = max_a/max_a.max()
            diff_win = norm_max_a*-1

        else:
            mask = np_klabel ==1
            print("acts.shape", acts.shape, mask.shape)
            norm_acts = acts/acts.max()
            a_fg = norm_acts[:,np_klabel==1]
            a_bg = norm_acts[:,np_klabel==0]
            max_fg = np.max(a_fg, axis=1, keepdims=True)
            max_bg = np.max(a_bg, axis=1, keepdims=True)
            print("max_fg", max_fg.shape, max_bg.shape)

            conc = np.concatenate((max_bg, max_fg), axis=1)

            asort = np.argsort(-conc, axis=1)

            sorted = conc[np.arange(conc.shape[0])[:,None], asort]

            diff_win = sorted[:,0] - sorted[:,1]

            w = asort[:,0] - asort[:,1] # 1 for fg and -1 for bg
            # w = asort[:,1] - asort[:,0] # -1 for fg and 0 for bg


            diff_win *=w

            # tfig, taxs = plt.subplots(1,1)
            # bins = np.linspace(norm_max_a.min(), norm_max_a.max(), 30)
            # taxs.hist(norm_max_a[w == -1], bins=bins, alpha=0.6, color="blue", label="bg")
            # taxs.hist(norm_max_a[w ==  1], bins=bins, alpha=0.6, color="red",  label="fg")
            # tfig.savefig("tmp.png")

            
        # self.axs_maxa_o[p_count].imshow(dec_dbm, cmap="tab10", extent=[emin, emax, emin, emax], origin='lower', alpha=0., vmax=9, vmin=0)
        self.axs_maxa_o[p_count].contour(self.xx, self.yy, dec_dbm, colors='k', linewidths=0.03)
        self.axs_maxa_d[p_count].contour(self.xx, self.yy, dec_dbm, colors='k', linewidths=0.03)
        self.axs_maxa_b[p_count].contour(self.xx, self.yy, dec_dbm, colors='k', linewidths=0.03)

        # self.axs_maxa_o[p_count].scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=max_c, cmap="tab10", vmin=0, vmax=9, alpha=norm_max_a, s=3.0)
        self.axs_maxa_o[p_count].scatter(self.x_emb_predic[corr_mask,0],self.x_emb_predic[corr_mask,1], c=max_c[corr_mask], cmap="tab10", vmin=0, vmax=9, alpha=norm_max_a[corr_mask], s=3.0)
        self.axs_maxa_o[p_count].scatter(self.x_emb_predic[wrong_mask,0],self.x_emb_predic[wrong_mask,1], facecolors=None, s=3.0, edgecolors="black")#alpha=norm_max_a[wrong_mask]





        # self.axs_maxa_b[p_count].scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=diff_win, cmap="seismic", vmin=-1, vmax=1, alpha=norm_max_a, s=5.0)
        self.axs_maxa_b[p_count].scatter(self.x_emb_predic[corr_mask,0],self.x_emb_predic[corr_mask,1], c=max_c[corr_mask], cmap="tab10", vmin=0, vmax=9, alpha=abs(diff_win)[corr_mask], s=3.0+20*norm_max_a[corr_mask])
        self.axs_maxa_b[p_count].scatter(self.x_emb_predic[wrong_mask,0],self.x_emb_predic[wrong_mask,1], facecolors=None, edgecolors="black", s=20*norm_max_a[wrong_mask])

        
        self.axs_maxa_d[p_count].scatter(self.x_emb_predic[corr_mask,0],self.x_emb_predic[corr_mask,1], c=max_c[corr_mask], cmap="tab10", vmin=0, vmax=9, alpha=abs(diff_win)[corr_mask], s=3.0)
        self.axs_maxa_d[p_count].scatter(self.x_emb_predic[wrong_mask,0],self.x_emb_predic[wrong_mask,1],facecolors=None, edgecolors="black" , s=3.0)
        
        self.axs_maxa_o[p_count].set_ylabel("max act (c=class, o=max_a)")
        self.axs_maxa_b[p_count].set_ylabel("max act (c=diff, o=max_a)")
        self.axs_maxa_d[p_count].set_ylabel("max act (c=class, o=diff)")


    

        #todo: get dice score!


    def run_model(self, p_count):

        self.torch_img_model.cuda()
        self.models["layer_2"][0].cuda()
        self.models["layer_3"][0].cuda()
        
        
        mean_dice_l1 = 0.
        mean_dice_l2 = 0.
        mean_dice_l3 = 0.
        mean_fdice = 0.0
        Nims = len(self.gt_imgs)
        for i, sample  in enumerate(zip(self.allimgs, self.all_limgs, self.gt_imgs)):
            with torch.no_grad():
                img_raw, img, gt_img = sample
                img_t = torch.tensor(img).unsqueeze(0).permute(0,3,1,2).cuda().float()
                res = self.torch_img_model(img_t)
                res[res<=0]=0 # relu

                res = maybe_resize(res, img_t.shape)

                sal_l1 = self.torch_img_dec(res.float())#[0,0]

                res = self.models["layer_2"][0](res)
                res[res<=0]=0 # relu
                res = maybe_resize(res, img_t.shape)
                sal_l2 = self.torch_img_dec(res.float())#[0,0]

                res = torch.nn.functional.avg_pool2d(res, kernel_size=3, stride=2, padding=0)
                res = self.models["layer_3"][0](res)
                res[res<=0]=0 # relu
                res = maybe_resize(res, img_t.shape)
                sal_l3 = self.torch_img_dec(res.float())#[0,0]

                sal_l1 = torch.nn.functional.softmax(sal_l1, dim=1)
                sal_l2 = torch.nn.functional.softmax(sal_l2, dim=1)
                sal_l3 = torch.nn.functional.softmax(sal_l3, dim=1)
                sal_l1 = sal_l1.argmax(axis=1)[0]
                sal_l2 = sal_l2.argmax(axis=1)[0]
                sal_l3 = sal_l3.argmax(axis=1)[0]
                sal_l1 = sal_l1.detach().cpu().numpy()
                sal_l2 = sal_l2.detach().cpu().numpy()
                sal_l3 = sal_l3.detach().cpu().numpy()


                if self.dataset == "schisto":
                    filter_component_by_area(sal_l1, area_range=[1000,9000])
                    filter_component_by_area(sal_l2, area_range=[1000,9000])
                    filter_component_by_area(sal_l3, area_range=[1000,9000])
                    
                
                dice = my_dice(sal_l1,gt_img)
                mean_dice_l1 += dice/Nims
                mean_dice_l2 += my_dice(sal_l2, gt_img)/Nims
                mean_dice_l3 += my_dice(sal_l3, gt_img)/Nims

        self.img_dice_l1 = mean_dice_l1
        self.img_dice_l2 = mean_dice_l2
        self.img_dice_l3 = mean_dice_l3


    def get_filters_max_act(self, activ, f_class):

        # max_a = activ.max(1)

        amax   = np.argmax(activ, axis=1)
        max_a  = activ[np.arange(activ.shape[0]), amax]

        f_class2 = np.array(f_class).reshape(-1)
        mclass = f_class2[amax]

        return max_a, mclass



        

    def get_filter_spec(self, label, activ):
        lvalues, counts = np.unique(label, return_counts=True)
        w = []
        a2 = activ/(activ.max()+1e-8)
        e = []
        for l in lvalues:
            t = label==l
            temp = a2*t
            temp = temp / (a2.sum() + 1e-8)

            prob = a2[t] /(a2[t].sum() + 1e-8)
            temp_entropy = entropy(temp)
            # temp_entropy = entropy(a2[t])
            e.append(temp_entropy)
            w.append(temp.sum())

        mask =  a2>0
        mlabel = label[mask]
        tlabels, tcounts = np.unique(mlabel, return_counts=True)
        probabilities = tcounts / len(mlabel)

        act_e  = entropy(probabilities)
        # act_e = -np.sum(probabilities * np.log(probabilities) / np.log(np.e))

        w = np.array(w)
        e = np.array(e)

        args = np.argsort(w)[::-1]
        sort_w = w[args]
        spec = sort_w[0] - sort_w[1]
        fclass = lvalues[args][0]
        major_class_entropy = e[args][0]

        # exit()
        return spec, fclass, major_class_entropy, act_e

        

if __name__ == "__main__":

    exps = [
        ["fish", [[0.75759, 0.49084, 1],[0.23558, 0.45938, 0]], "exp1"],
        ["fish", [[0.72743, 0.50071, 1],[0.20879, 0.45508, 0], [0.33581, 0.56748, 0]], "exp2"],

        ["plants", [[0.81941, 0.51732, 1],[0.44189, 0.23074, 0],[0.43978, 0.76015, 0]], "exp1"],
        # ["plants", [[0.80992, 0.52788, 1],[0.44295, 0.29258, 0]], "exp2"],

        ["schisto", [[0.91970, 0.57394, 1],[0.13139, 0.25749, 0],[0.15792, 0.69403, 0],[0.15603, 0.64048, 0]], "exp1"],
        # ["schisto", [[0.91970, 0.57394, 1],[0.13139, 0.25749, 0]], "exp2"],

        ["gbm2d", [[0.60517, 0.20093, 1],[0.03700, 0.43120, 0],[0.40978, 0.88813, 0]], "exp1"],
        # ["gbm2d", [[0.53588, 0.24590, 1],[0.02453, 0.74602, 0]], "exp2"],

        # ["refuge", [[0.21892, 0.04493, 1],[0.42581, 0.62565, 0],[0.12181, 0.81065, 0]], "exp1"],
        ["refuge", [[0.31604, 0.05045, 1],[0.73615, 0.51441, 0]], "exp2"]

    ]

    show_plots = False

    for mark_norm in [False]:
        for patches in [True]:
            for tune_bias in [True]:
                for tune_filters in [False]:
                    for e in exps:
                        dataset = e[0]
                        exp_n   = e[2]
                        points  = e[1]
                        explorer = PointExplorer(dataset=dataset, exp_n=exp_n, k_size=3, n_svox=25, split=1, 
                                                points=points, mark_norm=mark_norm, use_patches=patches,
                                                tune_bias=tune_bias, tune_filters=tune_filters, show_plots=show_plots)
                        print("--------------------------------")
                # break
    # plt.show(block=True)




'''
    1: x=0.68727, y=0.56855, label='1'
    2: x=0.24339, y=0.28890, label='0
    MEAN DICE IS 0.820  0.000'''

# plants
#     1: x=0.81941, y=0.51732, label='1'
# 2: x=0.44189, y=0.23074, label='0'
# 3: x=0.43978, y=0.76015, label='0'
# MEAN DICE IS 0.775  0.000


# schisto
# 1: x=0.91970, y=0.57394, label='1'
# 2: x=0.13139, y=0.25749, label='0'
# 3: x=0.15792, y=0.69403, label='0'
# 4: x=0.15603, y=0.64048, label='0'

# gbm2d
# 1: x=0.60517, y=0.20093, label='1'
# 2: x=0.03700, y=0.43120, label='0'
# 3: x=0.40978, y=0.88813, label='0'
# MEAN DICE IS 0.650  0.000


# refuge
# 1: x=0.21892, y=0.04493, label='1'
# 2: x=0.42581, y=0.62565, label='0'
# 3: x=0.12181, y=0.81065, label='0'
# MEAN DICE IS 0.347  0.000

# points = [[0.21892, 0.04493, 1],[0.42581, 0.62565, 0],[0.12181, 0.81065, 0]] #dice de 0.435/0.628
#     dataset = "schisto"