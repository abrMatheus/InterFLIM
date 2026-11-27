import torch

import numpy as np
from src.nnp import NNP, NNPInv
# from appa import appa as appa
import matplotlib.pyplot as plt
import os
from skimage.draw import disk

from src.functs import read_image
from skimage.color import rgb2lab, gray2rgb
from src.flim_tools import my_patchify

import pandas as pd
import time

from sklearn.manifold import TSNE

from matplotlib.widgets import Button
from dataclasses import dataclass
import tkinter as tk
from tkinter.simpledialog import askstring

from sklearn.metrics.pairwise import manhattan_distances, euclidean_distances

from CONFIG import config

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


from skimage import io, measure
def filter_component_by_area(saliency, area_range=[2500,10000]):
    sal = saliency
    # bin_sal = np.copy(sal)
    bin_sal = sal
    # bin_sal[sal>threshold_otsu(saliency)] = 1
    # bin_sal[sal<=threshold_otsu(saliency)] = 0
    sal[bin_sal == 0] = 0
    
    sal_components_image = measure.label(bin_sal, background=0, connectivity=2)
    sal_nb_components = sal_components_image.max()
    
    bbs = []
    for c_ in range(1,sal_nb_components+1):
        area = len(sal_components_image[sal_components_image == c_])
        # print("area ", area)
        
        if (area < area_range[0] or area > area_range[1]):
            saliency[sal_components_image == c_] = 0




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
            p_img = (p_img-mdata)/(sdata+0.001)

            dists = manhattan_distances(p_img, centers)

            max_i = np.argmin(dists)
            v = dists[max_i, 0]
            # print(p_img.dtype, img.dtype, centers.dtype, mdata.dtype)
            # print(v, max_i, centers[0,:5], p_img[max_i, :5], mdata[:5], sdata[:5], p_img.mean(0)[:5])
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

class PointExplorer:
    def __init__(self, dataset, k_size=3, n_svox=25, split=1, use_appa=False, mark_norm=False, use_patch=False,
                 tune_filters=False, tune_bias=False):
        self.dataset = dataset
        self.k_size  = k_size
        self.n_svox  = n_svox
        self.split   = split

        self.use_appa=use_appa
        self.mark_norm=mark_norm
        self.use_patch=use_patch

        self.tune_filters=tune_filters
        self.tune_bias   =tune_bias


        ################ trained files
        self.allimgs = None
        self.all_limgs = None
        self.nnp  = None
        self.inv_model = None
        self.x_emb_predic = None
        self.imfolder = None
        self.imlist = None
        self.z_patches = None
        self.labels = None



        # interactive data
        self.selected_points = []
        self.current_marker = None
        self.selected_centers = None
        self.markers = []
        self.kernel_labels = []


        self.torch_img_model = None
        self.torch_dbm_model = None
        self.torch_img_dec = None
        self.dbm_nd = None
        self.dbm_2d = None
        self.prev_wrong_mask = None


        self.fig = plt.figure(figsize=(20,7), constrained_layout=True)

        self.fig.subplots_adjust(wspace=0.05, hspace=0.1)
        gs = self.fig.add_gridspec(2,4)
        self.ax_proj = self.fig.add_subplot(gs[:, 0])
        self.ax_act     = self.fig.add_subplot(gs[0, 2])
        self.ax_dbm     = self.fig.add_subplot(gs[1, 2])
        self.ax_Iact  = self.fig.add_subplot(gs[1, 1])
        self.ax_I  = self.fig.add_subplot(gs[0, 1])

        self.ax_conf  = self.fig.add_subplot(gs[0, 3])


        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

        # Done button
        ax_button = plt.axes([0.20, 0.02, 0.06, 0.05])
        self.done_button = Button(ax_button, "Done")
        self.done_button.on_clicked(self.finish)


        ax_button = plt.axes([0.75, 0.02, 0.06, 0.05])
        self.done_button = Button(ax_button, "Plot L2")
        self.done_button.on_clicked(self.plot_l2)

        self.prepare_data()

        self.c_size = self.patches.shape[1]
        self.c_size = int(self.c_size/(self.k_size*self.k_size))
        self.Npatches = self.patches.shape[0]



    def set_axs_aspect_all(self):
        self.set_axs_aspect_ticks(self.ax_act)
        self.set_axs_aspect_ticks(self.ax_dbm)
        self.set_axs_aspect_ticks(self.ax_Iact)
        self.set_axs_aspect_ticks(self.ax_I)
        self.set_axs_aspect_ticks(self.ax_proj)
        self.set_axs_aspect_ticks(self.ax_conf)
        
        self.ax_proj.set_title("proj. Left drag: Draw | Right click: Erase | C: Clear")
        self.ax_act.set_title("Similarity Map")
        self.ax_dbm.set_title("Decision Map")
        self.ax_Iact.set_title("Similar patch/img")
        self.ax_I.set_title("Saliency map")
        self.ax_conf.set_title("Winning filter (c=class, o=diff)")

    def set_axs_aspect_ticks(self, ax):
        ax.set_box_aspect(1)
        ax.set_xticks([])
        ax.set_yticks([])
    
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

        self.mdata = self.patches.mean(0, keepdims=True)
        self.sdata = self.patches.std(0, keepdims=True)

        if self.use_appa:
            self.p_model  = appa.APPA(self.patches.shape[1],2)
            self.inv_model = NNPInv(2, self.patches.shape[1])

            self.p_model._model.load_state_dict(appa_dict)
            self.inv_model.load_state_dict(appa_inv_dict)
        
        else:
            self.p_model = NNP(self.patches.shape[1],2)
            self.inv_model = NNPInv(2, self.patches.shape[1])

            self.p_model.load_state_dict(nn_dict)
            self.inv_model.load_state_dict(nn_inv_dict)

        # plot proj

        self.z_patches = normalize_patch(self.patches, self.patches)

        self.x_emb_predic   = self.p_model.predict_no_grad(self.z_patches).detach().cpu().numpy()

        self.ax_proj.scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=self.labels, cmap='tab10', vmin=1, vmax=10, alpha=1.0, s=3, picker=True)
        self.set_axs_aspect_all()

        # dbm
        Npoints=51
        s_x = np.linspace(0, 1, Npoints)
        s_y = np.linspace(0, 1, Npoints)
        # full coordinate arrays
        self.xx, self.yy = np.meshgrid(s_x, s_y)
        self.dbm_nd = torch.zeros((1,Npoints, Npoints, self.z_patches.shape[1]))

        self.mesh_2d = np.concatenate((self.xx.reshape(Npoints,Npoints,1), self.yy.reshape(Npoints,Npoints,1)), axis=2)
        for i in range(0,Npoints):
            for j in range(0,Npoints):
                x,y = self.mesh_2d[i,j]

                click_2d = np.array([x,y]).reshape(1,2)
                click_nd = self.inv_model.predict(click_2d)
                z_click_nd = inverse_min_max(click_nd ,self.z_patches)
                z_click_nd = inverse_norm(z_click_nd, self.patches)
                self.dbm_nd[0,i,j,:] = torch.tensor(z_click_nd[0,:]) #todo: otimizar isso, conversao torch-np-torch

        self.dbm_nd = self.dbm_nd.permute(0,3,1,2).float().cuda()

        self.patch_1cycle = self.inv_model.predict(self.x_emb_predic)
        self.patch_1cycle = inverse_min_max(self.patch_1cycle ,self.z_patches)
        self.patch_1cycle = inverse_norm(self.patch_1cycle, self.patches)


    def on_key(self, event):
        if event.key == 'c':
            if len(self.selected_points)==0:
                return

            self.ax_proj.clear()
            self.ax_act.clear()
            self.ax_Iact.clear()
            self.ax_I.clear()
            self.ax_dbm.clear()
            self.ax_conf.clear()

            self.ax_proj.scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=self.labels, cmap='tab10', vmin=1, vmax=10, alpha=1.0, s=3, picker=True)
            self.set_axs_aspect_all()

            del self.torch_dbm_model
            del self.torch_img_dec
            del self.torch_img_model
            del self.selected_centers

            self.selected_points = []
            self.current_marker = None
            self.selected_centers = None
            self.markers = []
            self.kernel_labels = []
    
    
            self.torch_img_model = None
            self.torch_dbm_model = None
            self.torch_img_dec = None
            self.prev_wrong_mask = None

            self.fig.canvas.draw_idle()

    def delete_closest(self, x,y):
        if len(self.selected_points)==0:
            return
        t = np.array([[x,y,-1]])
        s2 = np.array(self.selected_points).reshape(-1,3)
        d=euclidean_distances(s2[:,:2], t[:,:2])
        min_dist = np.argmin(d)

        _ = self.selected_points.pop(min_dist)

        self.selected_centers = np.delete(self.selected_centers, min_dist, axis=0)

        self.ax_proj.clear()
        self.ax_act.clear()
        self.ax_Iact.clear()
        self.ax_I.clear()
        self.ax_dbm.clear()
        self.ax_conf.clear()

        self.ax_proj.scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=self.labels, cmap='tab10', vmin=1, vmax=10, alpha=1.0, s=3, picker=True)

        for i,p in enumerate(self.selected_points, start=1):
            self.ax_proj.scatter(p[0], p[1], color=["red","green"][int(p[2])], s=50, marker="*")
            self.ax_proj.text(
                p[0]+0.005, p[1]+0.005, p[2],
                fontsize=15,
                color=["red","green"][int(p[2])]
            )
    
        self.update_models() #update torch and dbm models based centers and labels
        
        self.show_updated_dbm()

        self.set_axs_aspect_all()



    

    def on_click(self, event):
        if event.inaxes != self.ax_proj:
            return
        if event.button !=1 and event.button !=3  :
            return

        x = event.xdata
        y = event.ydata
        
        if event.button ==3: #right click
            self.delete_closest(x,y)
            return
        
        print(f"x,y = [{x:.2f}, {y:.2f}]")

        click_2d = np.array([event.xdata,event.ydata]).reshape(1,2)

        self.ax_act.clear()
        self.ax_Iact.clear()
        self.ax_I.clear()
        self.ax_dbm.clear()
        self.ax_conf.clear()
        

        if self.current_marker is not None:
            self.current_marker.remove()

        self.current_marker = self.ax_proj.scatter(
            x, y, color="black", s=40, marker="*", #zonder=5
        )
        self.fig.canvas.draw_idle()

        self.inv_model.eval()
        click_nd = self.inv_model.predict(click_2d)
        z_click_nd = inverse_min_max(click_nd ,self.z_patches)

        

        n_filter=1
        center = z_click_nd
        best_a, best_I, b_name, best_coord, best_vector = get_best_act(self.allimgs, self.all_limgs,self.imfolder, self.imlist, center, self.mdata, self.sdata, self.k_size, n_filter)


        if self.use_patch:
            center = best_vector.reshape(1,-1).copy()
        else:
            center = inverse_norm(center, self.patches)

        if self.mark_norm:
            if self.selected_centers is None:
                tmp_centers = center
                tmean = np.zeros((1,tmp_centers.shape[1]))
                tstd  = np.ones((1,tmp_centers.shape[1]))
            else:
                tmp_centers = np.concatenate((self.selected_centers, center), axis=0)    
                tstd  = tmp_centers.std(0)
                tmean = tmp_centers.mean(0)
        else:
            tmean = self.mdata.reshape(1,-1)
            tstd  = self.sdata.reshape(1,-1)


        tmp_center = (center-tmean)/(tstd*tstd+0.001)
        bias = np.matmul(tmean, tmp_center.transpose())[0]
        acts = np.matmul(self.patches, tmp_center.transpose()).reshape(-1) - bias
        acts[acts<0]=0


        self.ax_act.scatter(self.x_emb_predic[:,0],self.x_emb_predic[:,1], c=acts, cmap='magma', alpha=1.0, s=3)
        
        self.ax_Iact.set_title(b_name)
        self.ax_Iact.imshow(best_a, cmap="magma")
        
        coords = [int(best_coord/best_I.shape[1]), best_coord%best_I.shape[1]]
        if coords[0] >= 4 and coords[0]<=best_I.shape[0]-4 and coords[1] >= 4 and coords[1]<=best_I.shape[1]-4:
            rr2, cc2 = disk((coords[0], coords[1]), 3)
            rr3, cc3 = disk((coords[0], coords[1]), 4)
        else:
            rr2, cc2 = disk((coords[0], coords[1]), 1)
            rr3, cc3 = disk((coords[0], coords[1]), 1)

        if best_I.ndim==2:
            best_I = gray2rgb(best_I)
        best_I[rr3, cc3,:] = [0,0,0]
        best_I[rr2, cc2,:] = [255,255,0]


        self.ax_I.imshow(best_I)

        self.set_axs_aspect_all()

        self.fig.canvas.draw()      # force immediate redraw
        self.fig.canvas.flush_events()

        # Ask for annotation
        root = tk.Tk()
        root.withdraw()

        label = askstring(
            "Point Annotation",
            f"Annotation for ({x:.2f}, {y:.2f}):"
        )

        root.destroy()

        if label is None:
            self.ax_act.clear()
            self.ax_Iact.clear()
            self.ax_I.clear()

            self.fig.canvas.draw_idle()
            return

        # Store point
        self.selected_points.append(
            [x,y,label]
        )
        self.kernel_labels.append(int(label))

        if self.selected_centers is None:
            self.selected_centers = center
        else:
            self.selected_centers = np.concatenate((self.selected_centers, center), axis=0)
        self.markers.append([b_name, coords, int(label)])

        # Permanently annotate plot

        self.ax_proj.scatter(x, y, color=["red","green"][int(label)], s=50, marker="*")
        self.ax_proj.text(
            x+0.005, y+0.005, label,
            fontsize=15,
            color=["red","green"][int(label)]
        )

        # update model
        self.update_models() #update torch and dbm models based centers and labels

        # print(self.dbm_nd.dtype, self.dbm_nd.shape, self.torch_dbm_model)
        # print(self.torch_img_dec)

        self.show_updated_dbm()

        self.set_axs_aspect_all()


        self.fig.canvas.draw_idle()

    def show_updated_dbm(self):
        self.torch_dbm_model.cuda()
        self.torch_dbm_model.eval()
        self.torch_img_dec.cuda()
        self.torch_img_dec.eval()
        

        # todo: show a dice score
        if self.use_patch:
            inp = torch.tensor(np.expand_dims(np.expand_dims(self.patch_1cycle, 2),3)).float()
        else:
            inp = torch.tensor(np.expand_dims(np.expand_dims(self.patch_1cycle, 2),3)).float()


        tmp = self.torch_dbm_model(inp.cuda())
        acts = torch.relu(tmp)

        tmp = self.torch_img_dec(acts)
        tmp = tmp.squeeze(-1).squeeze(-1)
        tmp = torch.nn.functional.softmax(tmp, dim=1)
        dec_p = tmp.argmax(axis=1).detach().cpu().numpy()

        #dbm -
        tmp = self.torch_dbm_model(self.dbm_nd)
        tmp = torch.relu(tmp)
        tmp = self.torch_img_dec(tmp)
        tmp = torch.nn.functional.softmax(tmp, dim=1)
        tmp = tmp.argmax(axis=1)
        dec_dbm = tmp.detach().cpu().numpy()[0]

        #show dbm
        self.ax_dbm.imshow(dec_dbm, cmap="tab10", extent=[0, 1, 0, 1], origin='lower', alpha=0.2, vmax=9, vmin=0)


        t_label = self.labels.ravel()-1

        wrong_mask = dec_p!=t_label
        corr_mask  = wrong_mask==False

        if self.prev_wrong_mask is None:
            c_emb = self.x_emb_predic[wrong_mask==False]
            w_emb = self.x_emb_predic[wrong_mask]
            self.ax_dbm.scatter(c_emb[:,0],c_emb[:,1], c=self.labels[wrong_mask==False], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10)

            self.ax_dbm.scatter(w_emb[:,0],w_emb[:,1], c=self.labels[wrong_mask], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10, edgecolor="black")
        else:
            now_corr_mask   = self.prev_wrong_mask*(wrong_mask==False)
            now_wrong_mask  = (self.prev_wrong_mask==False)*(wrong_mask) 

            wrong_wrong_m   = self.prev_wrong_mask*wrong_mask

            corr_corr_m     = (self.prev_wrong_mask==False) * (wrong_mask==False)

            nc_emb = self.x_emb_predic[now_corr_mask]
            nw_emb = self.x_emb_predic[now_wrong_mask]
            c_emb = self.x_emb_predic[corr_corr_m]
            w_emb = self.x_emb_predic[wrong_wrong_m]


            self.ax_dbm.scatter(c_emb[:,0],c_emb[:,1], c=self.labels[corr_corr_m], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10)
            self.ax_dbm.scatter(w_emb[:,0],w_emb[:,1], c=self.labels[wrong_wrong_m], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10, edgecolor="black")

            self.ax_dbm.scatter(nw_emb[:,0],nw_emb[:,1], c=self.labels[now_wrong_mask], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10, edgecolor="red")
            self.ax_dbm.scatter(nc_emb[:,0],nc_emb[:,1], c=self.labels[now_corr_mask], cmap='tab10', alpha=1.0, s=2, vmin=1, vmax=10, edgecolor="green")


        self.prev_wrong_mask = wrong_mask.copy()

        # dice = my_dice(dec_p.ravel(),t_label)
        
        # self.ax_dbm.set_xlabel(f"dice {dice:.3f}")


        #conf

        acts = acts.detach().cpu().numpy()[:,:,0,0]
        _, max_class = self.get_filters_max_act(acts, self.kernel_labels)

        if not 0 in self.kernel_labels: #only fg kernels
            max_act = np.max(acts, axis=1)
            norm_max_a = max_act/max_act.max()
            diff_win = norm_max_a
        elif not 1 in self.kernel_labels: #only bg kernels
            max_act = np.max(acts, axis=1)
            norm_max_a = max_act/max_act.max()
            diff_win = norm_max_a*-1

        else:
            np_klabel = np.array(self.kernel_labels)
            mask = np_klabel ==1
            norm_acts = acts/acts.max()
            a_fg = norm_acts[:,np_klabel==1]
            a_bg = norm_acts[:,np_klabel==0]
            max_fg = np.max(a_fg, axis=1, keepdims=True)
            max_bg = np.max(a_bg, axis=1, keepdims=True)
            conc = np.concatenate((max_bg, max_fg), axis=1)
            asort = np.argsort(-conc, axis=1)

            sorted = conc[np.arange(conc.shape[0])[:,None], asort]

            diff_win = sorted[:,0] - sorted[:,1]

            w = asort[:,0] - asort[:,1] # 1 for fg and -1 for bg

            diff_win *=w

        self.ax_conf.contour(self.xx, self.yy, dec_dbm, colors='k', linewidths=0.13)
        self.ax_conf.scatter(self.x_emb_predic[corr_mask,0],self.x_emb_predic[corr_mask,1], c=max_class[corr_mask], cmap="tab10", vmin=0, vmax=9, alpha=abs(diff_win)[corr_mask], s=3.0)
        self.ax_conf.scatter(self.x_emb_predic[wrong_mask,0],self.x_emb_predic[wrong_mask,1],facecolors=None, edgecolors="black" , s=1.0, alpha=abs(diff_win)[wrong_mask])

    def get_filters_max_act(self, activ, f_class):
        amax   = np.argmax(activ, axis=1)
        max_a  = activ[np.arange(activ.shape[0]), amax]

        f_class2 = np.array(f_class).reshape(-1)
        mclass = f_class2[amax]

        return max_a, mclass

    def update_models(self):
        f_size = self.selected_centers.shape[1]
        c_size = int(f_size/(self.k_size*self.k_size))
        o_size = self.selected_centers.shape[0]


        if self.mark_norm:
            if self.selected_centers.shape[0]==1:
                use_mean = np.zeros((1,self.selected_centers.shape[1]))
                use_std  = np.ones((1,self.selected_centers.shape[1]))
            else:
                use_mean = self.selected_centers.mean(0, keepdims=True)
                use_std  = self.selected_centers.std(0, keepdims=True)
        else:
            use_mean = self.mdata.reshape(1,-1)
            use_std  = self.sdata.reshape(1,-1)

        kernels_dbm = (self.selected_centers - use_mean)/(use_std*use_std+1e-8)
        bias_dbm    = np.matmul(use_mean, kernels_dbm.T)[0] + 1e-8

        kernels_img = kernels_dbm.copy()
        bias_img    = bias_dbm.copy()

        if self.torch_img_model is not None:
            del self.torch_img_model
            del self.torch_dbm_model
            del self.torch_img_dec
            
        self.torch_img_model = torch.nn.Conv2d(in_channels=c_size, out_channels=o_size, kernel_size=self.k_size, stride=1, bias=True, padding=0)
        self.torch_img_dec = torch.nn.Conv2d(in_channels=o_size, out_channels=2, kernel_size=1, stride=1, bias=False, padding=0)
        self.torch_dbm_model = torch.nn.Conv2d(in_channels=self.selected_centers.shape[1], out_channels=o_size, kernel_size=1, stride=1, bias=True, padding=0)


        kernels_dbm = kernels_dbm.reshape(o_size,1,1,f_size).copy()
        kernels_dbm = torch.tensor(kernels_dbm).permute(0,3,1,2)

        kernels_img = kernels_img.reshape(o_size,self.k_size,self.k_size,c_size)
        kernels_img = torch.tensor(kernels_img).permute(0,3,1,2)


        self.torch_img_model.weight = torch.nn.Parameter(kernels_img.float())
        self.torch_img_model.bias = torch.nn.Parameter(-torch.tensor(bias_img).float())

        self.torch_dbm_model.weight = torch.nn.Parameter(kernels_dbm.float())
        self.torch_dbm_model.bias = torch.nn.Parameter(-torch.tensor(bias_dbm).float())


        labels = []
        for i in range(o_size):
            l = self.markers[i][2]
            if l>0:
                l= [0,1]
            else:
                l= [1,0]
            labels.append(l)
        labels = np.array(labels).transpose()

        dec_weights = torch.nn.Parameter(torch.tensor(labels).reshape(2,o_size,1,1).float())
        self.torch_img_dec.weight = torch.nn.Parameter(dec_weights)


        self.tune_model()

    def tune_model(self):

        if self.tune_filters==False and self.tune_bias == False:
            return

        inp = torch.tensor(self.patch_1cycle.reshape(self.Npatches,3,3,self.c_size)).permute(0,3,1,2).float().cuda()

        self.torch_img_model.cuda()
        self.torch_img_dec.cuda()

        self.torch_img_model.weight.requires_grad = self.tune_filters
        self.torch_img_model.bias.requires_grad = self.tune_bias

        t_label = torch.tensor(self.labels.ravel()-1).float()

        ######
        tmp = self.torch_img_model(inp)
        tmp = torch.relu(tmp)
        tmp = self.torch_img_dec(tmp.float())
        dec_p = tmp.squeeze(-1).squeeze(-1)
        dec_bin = torch.nn.functional.softmax(dec_p, dim=1)
        dec_bin = dec_bin.argmax(axis=1).detach().cpu().numpy()
        i_dsc = my_dice(dec_bin.ravel(), self.labels.ravel()-1)
    

        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.torch_img_model.parameters()),
            lr=1.2
        )
        epochs=50
        c_weight = torch.tensor([0.1, 1.0])

        criterion = DiceLoss(weight=c_weight)
        
        train_ds = torch.utils.data.TensorDataset(inp, t_label)
        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=4098, shuffle=False)

        for p in self.torch_img_dec.parameters():
            p.requires_grad = False

        tr_loss = []
        acc_log = []

        self.torch_img_model.train()
        for epoch in range(epochs):

            all_preds = None
            all_labels = None
            running_loss = 0.0
            for i, data in enumerate(train_dl, 0):
                inputs, labels = data

                optimizer.zero_grad()

                tmp = self.torch_img_model(inputs.cuda())
                tmp = torch.relu(tmp)

                tmp = self.torch_img_dec(tmp.float())
                dec_p = tmp.squeeze(-1).squeeze(-1)
                dec_bin = dec_p.clone()

                loss = criterion(dec_p, labels.int().cuda())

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

        co,a,_,_  = self.torch_dbm_model.weight.shape

        with torch.no_grad():
            new_weight = (
                self.torch_img_model.weight
                .permute(0,2,3,1)
                .reshape(co,a,1,1)
            )
            
            self.torch_dbm_model.weight.copy_(new_weight)
            self.torch_dbm_model.bias.copy_(self.torch_img_model.bias.reshape(self.torch_dbm_model.bias.shape))
        self.torch_img_model.cpu()
        self.torch_img_dec.cpu()
        self.torch_img_model.eval()
        self.torch_img_model.weight.requires_grad = False
        self.torch_img_model.bias.requires_grad = False

        fig, axs = plt.subplots(1,1)
        axs.plot(tr_loss)
        ax_acc = axs.twinx()
        axs.set_ylabel("loss")
        ax_acc.plot(acc_log, c='orange')
        ax_acc.set_ylabel("dsc", color="orange")

        plt.show()

        # print(f"i f dice: {i_dsc:.3f} x {running_dsc:.3f}")


    def finish(self, event):
        print("FINISH")
        print("\nCollected points:\n")

        for i, p in enumerate(self.selected_points, start=1):
            print(
                f"{i}: x={p[0]:.5f}, "
                f"y={p[1]:.5f}, "
                f"label='{p[2]}'"
            )
        
        self.run_pipeline()


    def run_pipeline(self):

        self.torch_img_model.cuda()

        o_size = self.selected_centers.shape[0]

        mean_dice = 0.0
        mean_fdice = 0.0
        Nims = len(self.gt_imgs)
        for i, sample  in enumerate(zip(self.allimgs, self.all_limgs, self.gt_imgs)):
            with torch.no_grad():
                img_raw, img, gt_img = sample
                img_t = torch.tensor(img).unsqueeze(0).permute(0,3,1,2).cuda().float()
                res = self.torch_img_model(img_t)
                res[res<=0]=0 # relu

                res = maybe_resize(res, img_t.shape)

                sal_l1 = self.torch_img_dec(res)

                sal_l1 = torch.nn.functional.softmax(sal_l1, dim=1)
                sal_l1 = sal_l1.argmax(axis=1)[0]
                sal_l1 = sal_l1.detach().cpu().numpy()

                dice = my_dice(sal_l1,gt_img)


                mean_dice += dice/Nims

                if self.dataset == "schisto":
                    filter_component_by_area(sal_l1, area_range=[1000,9000])
                    dice = my_dice(sal_l1,gt_img)

                    mean_fdice += dice/Nims


        fig2, axs2 = plt.subplots(1, o_size + 3)

        for i in range(o_size):
            axs2[i+1].imshow(res[0,i].detach().cpu().numpy(), cmap="inferno")
            m = res[0,i].detach().cpu().numpy().max()
            a1 = res[0,i].detach().cpu().numpy()[0,0]#[120,120]
            a2 = res[0,i].detach().cpu().numpy()[0,0]#[150,70]
            axs2[i+1].set_title(f"act{i} {m:.2f} {a1:.2f} {a2:.2f}")
        
        axs2[-2].imshow(sal_l1, cmap="gray")
        axs2[-1].imshow(gt_img, cmap="gray")
        axs2[0].imshow(img_raw)

        axs2[0].set_title("Img")
        # axs2[-2].set_title("Pred.")
        axs2[-2].set_title(f"pred")
        axs2[-1].set_title("GT")

        plt.show()

        print(f"MEAN DICE IS {mean_dice:.3f} {mean_fdice:.3f}")


    def plot_l2(self,event):

        folder = f"s_patches/{self.dataset}/s_{self.split}/n_{self.n_svox}/k_{self.k_size}/"

        if os.path.exists(folder):
            patches_l2 = np.load(f"{folder}/not_norm_patches_l2.npy")            
            r_patches2 = torch.tensor(patches_l2.reshape(self.Npatches, 5, 5, self.c_size)).permute(0,3,1,2)
            act2 = self.torch_img_model(r_patches2.float())
            act2[act2<0] = 0
            act2 = act2.detach().numpy().reshape(self.Npatches,-1)
            print("computing tsne for second layer", act2.shape)
            x_embedded_l2 = TSNE(n_components=2, learning_rate='auto',init='random', random_state=42).fit_transform(act2)
            print("done")

            fig3, axs3 = plt.subplots(1,1, figsize=(4,4))
            axs3.scatter(x_embedded_l2[:,0],x_embedded_l2[:,1], c=self.labels, cmap='tab10', alpha=1.0, s=1, vmin=1, vmax=10)
            plt.show()


if __name__ == "__main__":

    explorer = PointExplorer(dataset="fish", k_size=3, n_svox=25, split=1, use_patch=False, mark_norm=False, tune_bias=True)
    plt.show(block=True)