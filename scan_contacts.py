import numpy as np
import pickle
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['MNE_3D_BACKEND'] = 'pyvista'
import pyvista
pyvista.OFF_SCREEN = True


from rdm_tools_new import *
#from permute_digits import digit_permutator
from paths_and_constants import *
from channel_selection_new import select_channels_by_regions#, get_sublist_by_importance
from select_by_periodicity import contact_subset_by_periodicity
from response_classifier import response_classifier

import tqdm
import shutil

import mne
from mne.viz import Brain
from nilearn import datasets, plotting

#from itertools import combinations
import argparse
import sys





# def split_session_to_fake_sessions(contact_list, segment_size=3, pair_idx=1):

#     for i_contact, contact in enumerate(contact_list):
#         contact['second'] = contact['first'][int(pair_idx*segment_size):int((pair_idx+1)*segment_size)]
#         contact['first'] = contact['first'][:segment_size]

#     return contact_list

    
    
    




def get_contact_subset(data_1C, data_2C, data_3C, data_1R, data_2R, data_3R, 
                       contact_info, boundary_sec, USE='ALL', SPLIT='ALL'):#, hr_type='short'):

    # # now find "responsive" contacts
    # #if USE != 'ALL':
    # psth_by_cntct = (data_1C.mean(axis=0) + data_2C.mean(axis=0) + data_3C.mean(axis=0)) / 3
    # #rr = np.median(psth_by_cntct[:, 1:], axis=-1) / psth_by_cntct[:, 0]
    # if hr_type == 'short':
    #     mask_baseline = ((boundary_sec >= -0.5) * (boundary_sec < 0))[:-1]
    #     mask_response = ((boundary_sec >= 0.25) * (boundary_sec < 0.75))[:-1]
    # if hr_type == 'long':
    #     mask_baseline = ((boundary_sec >= -0.5) * (boundary_sec < 0))[:-1]
    #     mask_response = ((boundary_sec >= 0) * (boundary_sec < 5))[:-1]
    # if hr_type == 'max':
    #     mask_baseline = ((boundary_sec >= -0.5) * (boundary_sec < 0))[:-1]
    #     mask_response = ((boundary_sec >= 0) * (boundary_sec < 10))[:-1]
    # rr = psth_by_cntct[:, mask_response].mean(axis=-1) / psth_by_cntct[:, mask_baseline].mean(axis=-1)
    if USE == 'ALL':
        use_mask =np.ones(rr.shape, dtype='bool')
    # # if USE == 'NON_RESP':
    # #     rr = np.maximum(rr, 1/rr)
    # #     thd = np.quantile(rr, 1/3)
    # #     use_mask = rr < thd
    # if USE == 'RESP':
    #     thd = np.quantile(rr, 2/3)
    #     thd = np.sort(rr)[::-1][min(rr.size - 1, 200)]
    #     use_mask = rr > thd
    # if USE == 'HIGH_RESP':
    #     #thd = np.quantile(rr, 0.975)
    #     thd = max(np.sort(rr)[::-1][min(rr.size - 1, max(25, int(rr.size / 3)))], 1.1)
    #     if hr_type == 'max':
    #         thd = max(np.sort(rr)[::-1][min(rr.size - 1, max(25, int(rr.size / 3)))], 1.05)
    #     use_mask = rr > thd
    #     print('>>>>> PICKED', use_mask.sum(), 'CONTACTS FOR', USE)
    # if USE == 'NON_RESP':
    #     thd = max(np.sort(rr)[::-1][min(rr.size - 1, max(25, int(rr.size / 3)))], 1.1)
    #     if hr_type == 'max':
    #         thd = max(np.sort(rr)[::-1][min(rr.size - 1, max(25, int(rr.size / 3)))], 1.05)
    #     use_mask = rr <= thd
    #     print('>>>>> PICKED', use_mask.sum(), 'CONTACTS FOR', USE)
    #
    data_1C_ = data_1C[:, use_mask]
    data_2C_ = data_2C[:, use_mask]
    data_3C_ = data_2C[:, use_mask]
    data_1R_ = data_1R[:, use_mask]
    data_2R_ = data_2R[:, use_mask]
    data_3R_ = data_2R[:, use_mask]
    contact_info_ = [contact_info[i] for i in np.argwhere(use_mask).flatten().astype(int)]
    
    # split
    if SPLIT == 'ODD':
        split_mask = ((-1) ** np.arange(len(contact_info_))) > 0
    if SPLIT == 'EVEN':
        split_mask = ((-1) ** np.arange(len(contact_info_))) < 0
    if SPLIT != 'ALL':
        data_1C_ = data_1C_[:, split_mask]
        data_2C_ = data_2C_[:, split_mask]
        data_3C_ = data_3C_[:, split_mask]
        data_1R_ = data_1R_[:, split_mask]
        data_2R_ = data_2R_[:, split_mask]
        data_3R_ = data_3R_[:, split_mask]
        contact_info_ = [contact_info_[i] for i in np.argwhere(split_mask).flatten().astype(int)]
    
    # re-generate mask
    mask = np.zeros(use_mask.shape, dtype=bool)
    use_idxes = np.argwhere(use_mask).flatten() if SPLIT=='ALL' else np.argwhere(use_mask).flatten()[split_mask]
    mask[use_idxes] = True
     
    return data_1C_, data_2C_, data_3C_, data_1R_, data_2R_, data_3R_, contact_info_, mask


# def contact_subset_by_consistancy(data_sel_, boundary_sec_, contact_info_, USE):

#     data_sel = resample_epoch(data_sel_, fs=None, tscale=boundary_sec_[:-1], boundary_sec=np.arange(start=0, stop=9.9, step=0.1))
#     nepochs, ncntcts, nsmpls = data_sel.shape
#     c = np.zeros(ncntcts)
#     p = np.zeros(ncntcts)
#     num_epochs = (data_sel.mean(axis=-1) > 1e-12).sum(axis=0)
#     for i_cntct in range(ncntcts):
#         epoch_set = data_sel[:num_epochs[i_cntct], i_cntct]
#         epoch_mean = epoch_set.mean(axis=0)
#         epoch_std = epoch_set.std(axis=0)
#         epoch_sem = epoch_std / np.sqrt(num_epochs[i_cntct])
#         c[i_cntct] = np.linalg.norm(epoch_sem) / np.linalg.norm(epoch_mean)
#         # now calculate correlation with average epoch
#         for i_epoch in range(num_epochs[i_cntct]):
#             p[i_cntct] += pierson(epoch_mean, epoch_set[i_epoch])
#         p[i_cntct] /= num_epochs[i_cntct]
    
#     use_mask = p > 0.45
#     use_mask = np.logical_not(use_mask) if USE == 'NON_RESP' else use_mask
#     use_mask = np.ones_like(use_mask).astype(bool) if USE == 'ALL' else use_mask
#     contact_info_ = [contact_info_[i] for i in np.argwhere(use_mask).flatten().astype(int)]

#     return contact_info, use_mask




ALL_REGIONS = ['bankssts', 'caudalanteriorcingulate', 'caudalmiddlefrontal', 'cuneus', 'entorhinal', 'frontalpole', 'fusiform', 
               'inferiorparietal', 'inferiortemporal', 'insula', 'isthmuscingulate', 'lateraloccipital', 'lateralorbitofrontal',
               'lingual', 'medialorbitofrontal', 'middletemporal', 'mix', 'paracentral', 'parahippocampal', 'parsopercularis',
               'parsorbitalis', 'parstriangularis', 'pericalcarine', 'postcentral', 'posteriorcingulate', 'precentral', 'precuneus',
               'rostralanteriorcingulate', 'rostralmiddlefrontal', 'superiorfrontal', 'superiorparietal', 'superiortemporal',
               'supramarginal', 'temporalpole', 'transversetemporal']

RESPONSIVE_REGIONS = ['cuneus', 'pericalcarine', 'postcentral', 'precentral', 'lingual', 'superiorparietal', 
                      'inferiortemporal', 'middletemporal', 'fusiform', 'lateraloccipital']

EXTENSION_REGIONS = ['bankssts', 'caudalmiddlefrontal', 'inferiorparietal', 'insula', 'lateralorbitofrontal',
                     'parsopercularis', 'parstriangularis', 'precuneus', 'rostralmiddlefrontal', 'superiorfrontal',
                     'superiortemporal']

    

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')



import re
import matplotlib.pyplot as plt
import numpy as np
from nilearn import datasets, plotting
from nilearn.surface import load_surf_mesh

from mpl_toolkits.mplot3d import proj3d


# def _parse_region_and_hemi(raw_name: str):
#     """Extract (base_name, hemi) where hemi is 'left', 'right', or None."""
#     s = str(raw_name).strip()
#     hemi = None
#     m = re.search(r"[-_](L|R|LH|RH)$", s, flags=re.IGNORECASE)
#     if m:
#         tag = m.group(1).lower()
#         hemi = "left" if tag.startswith("l") else "right"
#         s = s[: m.start()]
#     return s.strip(), hemi


# def _clean_key(name: str) -> str:
#     return re.sub(r"[^a-z0-9]+", "", name.lower())



##############################################################################
#                                                                            #
#      NILEARN SERVICE FUNCTION
#                                                                            #
##############################################################################

import numpy as np
from nilearn.surface import load_surf_mesh


def compute_vertex_normals(coords, faces):
    """Compute area-weighted outward-ish vertex normals for a closed hemisphere mesh."""
    v0 = coords[faces[:, 0]]
    v1 = coords[faces[:, 1]]
    v2 = coords[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)  # unnormalized -> weighted by triangle area

    vert_normals = np.zeros_like(coords, dtype=float)
    np.add.at(vert_normals, faces[:, 0], face_normals)
    np.add.at(vert_normals, faces[:, 1], face_normals)
    np.add.at(vert_normals, faces[:, 2], face_normals)

    # Ensure normals point outward from mesh center
    center = coords.mean(axis=0)
    outward_sign = np.sign(np.sum(vert_normals * (coords - center), axis=1, keepdims=True))
    vert_normals *= np.where(outward_sign == 0, 1.0, outward_sign)

    norms = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    return vert_normals / np.maximum(norms, 1e-12)


def get_camera_direction(ax3d):
    """Unit vector pointing from the 3D target toward the camera."""
    elev = np.deg2rad(ax3d.elev)
    azim = np.deg2rad(ax3d.azim)
    x = np.cos(elev) * np.cos(azim)
    y = np.cos(elev) * np.sin(azim)
    z = np.sin(elev)
    vec = np.array([x, y, z], dtype=float)
    return vec / np.linalg.norm(vec)


def is_region_visible(label_vertices, coords, vert_normals, cam_dir, min_facing_frac=0.35):
    """Return True if enough of the region's vertices face the current camera."""
    if label_vertices.size == 0:
        return False
    dots = vert_normals[label_vertices] @ cam_dir
    facing_frac = np.mean(dots > 0.0)
    return facing_frac >= min_facing_frac

##############################################################################
#                                                                            #
#      END OF NILEARN SERVICE FUNCTION
#                                                                            #
##############################################################################

import numpy as np
from mpl_toolkits.mplot3d import proj3d
import tqdm


def compute_vertex_visibility_mask(coords, faces, normals, ax, eps=1e-2):
    """
    Return a boolean mask of shape (len(coords),) where True means
    front-facing and not occluded by another part of the mesh.
    # """
    # ax.figure.canvas.draw()
    proj = ax.get_proj()

    # # Project all vertices into 3D projection space (x2, y2, z2)
    # # Note: in Matplotlib's projection matrix, smaller/larger z2 depends on proj;
    # # transforming along camera forward axis gives exact signed depth.
    cam_dir = get_camera_direction(ax)  # unit vector pointing from camera toward target
    cam_dir = cam_dir / np.linalg.norm(cam_dir)

    # Signed distance along viewing ray (larger = further away from camera)
    depth = coords @ cam_dir

    # 2D screen/data coordinates for spatial proximity test
    x2, y2, _ = proj3d.proj_transform(coords[:, 0], coords[:, 1], coords[:, 2], proj)
    pts2d = np.column_stack([x2, y2])

    # Front-facing check first
    facing = (normals @ cam_dir) < 0.0

    # Triangle centroids and depths in 2D/1D
    tri_pts2d = pts2d[faces]          # (n_faces, 3, 2)
    tri_depth = depth[faces].mean(axis=1)  # (n_faces,)
    tri_centers2d = tri_pts2d.mean(axis=1) # (n_faces, 2)
    # Approximate radius in projected 2D space for fast bounding rejection
    tri_radii = np.max(np.linalg.norm(tri_pts2d - tri_centers2d[:, None, :], axis=2), axis=1)

    visible = np.zeros(len(coords), dtype=bool)
    candidate_indices = np.flatnonzero(facing)

    print('estimating occlusion')
    for v_idx in tqdm.tqdm(candidate_indices):
        v_xy = pts2d[v_idx]
        v_d = depth[v_idx]

        # Triangles strictly closer to the camera than this vertex
        closer_mask = tri_depth < (v_d - eps)
        if not np.any(closer_mask):
            visible[v_idx] = True
            continue

        c_centers = tri_centers2d[closer_mask]
        c_radii = tri_radii[closer_mask]
        c_faces = faces[closer_mask]

        # Exclude triangles that contain this vertex itself
        not_incident = ~np.any(c_faces == v_idx, axis=1)
        if not np.any(not_incident):
            visible[v_idx] = True
            continue

        c_centers = c_centers[not_incident]
        c_radii = c_radii[not_incident]
        c_tris = tri_pts2d[closer_mask][not_incident]

        # Quick 2D bounding circle filter
        dists = np.linalg.norm(c_centers - v_xy, axis=1)
        near_mask = dists <= c_radii
        if not np.any(near_mask):
            visible[v_idx] = True
            continue

        # Exact 2D point-in-triangle test for remaining near triangles
        occluded = False
        for t in c_tris[near_mask]:
            v0 = t[2] - t[0]
            v1 = t[1] - t[0]
            v2 = v_xy - t[0]

            dot00 = np.dot(v0, v0)
            dot01 = np.dot(v0, v1)
            dot02 = np.dot(v0, v2)
            dot11 = np.dot(v1, v1)
            dot12 = np.dot(v1, v2)

            denom = dot00 * dot11 - dot01 * dot01
            if abs(denom) < 1e-12:
                continue
            inv_denom = 1.0 / denom
            u = (dot11 * dot02 - dot01 * dot12) * inv_denom
            v = (dot00 * dot12 - dot01 * dot02) * inv_denom

            if (u >= 0.0) and (v >= 0.0) and (u + v <= 1.0):
                occluded = True
                break

        visible[v_idx] = not occluded

    return visible    


class visualizer:

    def __init__(self):

        # 1. load/download fsaverage
        fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
        subjects_dir = fs_dir.parent
        self.subject = 'fsaverage'
        self.fsaverage = datasets.fetch_surf_fsaverage(self.subject)

        # load Labels for atlas Desikan-Killiany (aparc) for both hemispheres
        self.labels = mne.read_labels_from_annot(self.subject, parc='aparc', subjects_dir=subjects_dir)

        self.mesh_left = self.fsaverage.pial_left
        self.coords_lh, self.faces_lh = load_surf_mesh(self.mesh_left)
        self.mesh_right = self.fsaverage.pial_right
        self.coords_rh, self.faces_rh = load_surf_mesh(self.mesh_right)


    def _visualize_hemi(self, hemi_sel, stat_map, view_sel,vmin, vmax, fig_base_name, hemi_centers, hemi_labels, ax):


        if hemi_sel == 'right':
            mesh = self.mesh_right
            bg_map_hemi = self.fsaverage.sulc_right
            coords, faces = self.coords_rh, self.faces_rh
        if hemi_sel == 'left':
            mesh = self.mesh_left
            bg_map_hemi = self.fsaverage.sulc_left
            coords, faces = self.coords_lh, self.faces_lh

        #fig = plotting.plot_surf_stat_map(
        plotting.plot_surf_stat_map(
            mesh, stat_map, hemi=hemi_sel, view=view_sel,
            bg_map= bg_map_hemi, 
            colorbar=True, cmap='coolwarm', vmin=vmin, vmax=vmax, cbar_tick_format='%.1f',
            bg_on_data=False, alpha=0.15, figure=ax.figure, axes=ax,
            title=fig_base_name + ' {} Hemisphere'.format(hemi_sel) + '\n({})'.format(view_sel)#, figure=axes[0]
        )
        
        normals = compute_vertex_normals(coords, faces)
        hemi_code = hemi_sel[0] + 'h'
        h_by_base = {l.name.rsplit("-", 1)[0]: l for l in self.labels if l.hemi == hemi_code}
        ax3d = ax#fig.axes[0]
        ax.figure.canvas.draw()
        cam_dir = get_camera_direction(ax3d)
        #
        visibility_filname = os.path.join(FIG_FOLDER, 'CACHE', 'nilearn_mesh_visibility_{}_{}.npy'.format(hemi_sel, view_sel))
        try:
            vis_mask = np.load(visibility_filname)
        except:
            print('visibility mask for {}_{} not found, calculation visibility'.format(hemi_sel, view_sel))
            vis_mask = compute_vertex_visibility_mask(coords, faces, normals, ax3d)
            os.makedirs(os.path.dirname(visibility_filname), exist_ok=True)
            np.save(visibility_filname, vis_mask)
        #
        for (region, center) in zip(hemi_labels, hemi_centers):
            x, y, z = center
            lbl = h_by_base.get(region.rsplit("-", 1)[0])
            if lbl is None:
                continue 
            visibility_frac = vis_mask[lbl.vertices].mean()
            visibility_cnt = vis_mask[lbl.vertices].sum()
            is_visible = visibility_frac > 0.25#is_region_visible(lbl.vertices, coords, normals, cam_dir, min_facing_frac=0.25)
            print(hemi_sel, view_sel, region, center, '\t{} vertices  ({:3.1f} perecent) are visible'.format(visibility_cnt, visibility_frac*100))#is_visible, lbl)
            is_visible = True
            if is_visible:#x > -2.0:
                #ax3d.set_proj_type('persp')
                x2, y2, _ = proj3d.proj_transform(x, y, z, ax3d.get_proj())
                disp_x, disp_y = ax3d.transData.transform((x2, y2))
                ax_x, ax_y = ax3d.transAxes.inverted().transform((disp_x, disp_y))
                shft_x = -0.06 * cam_dir[0]
                shft_y = 0.08
                ax_x, ax_y = ax_x - shft_x, ax_y - shft_y
                print(cam_dir, hemi_sel, shft_x, shft_y)
                #print('\n\n', x, y, z, '   --->  ', x2, y2, '  #  ', disp_x, disp_y, '  #  ', ax_x, ax_y)
                # ax3d.text(x, y, z, region, fontsize=4, color="red", ha="center", va="center",
                #         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.5))
                ax3d.text2D(ax_x, ax_y, region, transform=ax3d.transAxes,
                          fontsize=4, color="black", ha="center", va="center")
        # ax3d.set_rasterized(True)
        # fig.savefig(fig_base_name, dpi=300)
        # plt.close()




    def visualize(self, regions, values, fig_base_name='brain map', view='lateral'):

        n_verts = 163842
        stat_map_lh = np.full(n_verts, np.nan, dtype=float)#np.zeros(n_verts)
        stat_map_rh = np.full(n_verts, np.nan, dtype=float)#np.zeros(n_verts)
        #
        labels_lh, centers_lh = [], []
        labels_rh, centers_rh = [], []


        for i_region, region in enumerate(regions):
            for label in self.labels:
                base_name = label.name#.rsplit('-', 1)[0]
                if region == base_name.replace('-rh', '-R').replace('-lh', '-L'):
                    val = values[i_region]
                    if label.hemi == 'lh':
                        stat_map_lh[label.vertices] = val
                        centers_lh.append(self.coords_lh[label.vertices].mean(axis=0))
                        labels_lh.append(region)
                    elif label.hemi == 'rh':
                        stat_map_rh[label.vertices] = val
                        centers_rh.append(self.coords_rh[label.vertices].mean(axis=0))
                        labels_rh.append(region)


        #fsaverage = self.fsaverage

        vmin = min(values)
        vmax = max(values)
        fig, ax = plt.subplots(1, 2, figsize=(10, 6), subplot_kw={'projection': '3d'})

        # right hemisphere
        self._visualize_hemi(hemi_sel='right', stat_map=stat_map_rh, view_sel=view, vmin=vmin, vmax=vmax,
                            fig_base_name=fig_base_name + '  rh', hemi_centers=centers_rh, hemi_labels=labels_rh, ax=ax[1])
        # left hemisphere
        fname = os.path.join(FIG_FOLDER, '{} {} lh.pdf'.format(fig_base_name, view))
        self._visualize_hemi(hemi_sel='left', stat_map=stat_map_lh, view_sel=view, vmin=vmin, vmax=vmax,
                            fig_base_name=fig_base_name + '  lh', hemi_centers=centers_lh, hemi_labels=labels_lh, ax=ax[0])

        [ax_.set_rasterized(True) for ax_ in ax]
        fname = os.path.join(FIG_FOLDER, '{} {}.pdf'.format(fig_base_name, view))
        fig.savefig(fname, dpi=300)
        plt.close()
        








if __name__ == '__main__':
    
    print('\n\n***************\n\nstarting\n\n*********************\n\n')
    
# 1. Set up the argument parser
    parser = argparse.ArgumentParser(description="Run session analysis with custom parameters.")
    
    # 2. Define the parameters with their current default values
    parser.add_argument('--NUM_SESSIONS', type=int, default=1, choices=[1, 2, 3],
                        help='Number of sessions (1, 2, or 3)')
    parser.add_argument('--SELECT_BY_EPOCHS', type=str, default='all', choices=['all', 'odd', 'even', 'first', 'second'],
                        help='Epoch selection strategy')
    parser.add_argument('--CALC_BY_EPOCHS', type=str, default='all', choices=['all', 'odd', 'even', 'first', 'second'],
                        help='Epoch calculation strategy')
    parser.add_argument('--X_CNCT_CNTCTS', type=str2bool, default=False,
                        help='Cross-connect contacts (True/False)')
    parser.add_argument('--X_CNCT_EPOCHS', type=str2bool, default=True,
                        help='Cross-connect epochs (True/False)')
    parser.add_argument('--HR_SELECT_TYPE', type=str, default='short', choices=['short', 'max', 'consistancy', 'periodicity'],
                        help='creterinon for selecting responsive contacts')

    # 3. Parse the arguments from the command line
    args = parser.parse_parser() if hasattr(parser, 'parse_parser') else parser.parse_args()

    # 4. Map them to your existing variable names
    NUM_SESSIONS = args.NUM_SESSIONS
    SELECT_BY_EPOCHS = args.SELECT_BY_EPOCHS
    CALC_BY_EPOCHS = args.CALC_BY_EPOCHS
    X_CNCT_CNTCTS = args.X_CNCT_CNTCTS
    X_CNCT_EPOCHS = args.X_CNCT_EPOCHS
    HR_SELECT_TYPE = args.HR_SELECT_TYPE

    # --- Your remaining static constants stay the same ---
    print('\n\n***************\n\nstarting\n\n*********************\n\n')
    
    V_SAMP_PER_SEC = 10
    V_SAMP_PER_SEC_RDM = 1
    MIN_TGAP, MAX_TGAP = 24, 480
    CONTACT_SPLIT = None 
    RAW_EPOCH_AVG = 1
    SELECT_BY_REGION = True
    SEM_BY_CONTACT = True

    # Keep your structural assertion safety check
    assert NUM_SESSIONS in [1, 2, 3]

    # Print parsed parameters to verify they look correct in logs
    print(f"Running with: NUM_SESSIONS={NUM_SESSIONS}, SELECT_BY_EPOCHS='{SELECT_BY_EPOCHS}', "
          f"CALC_BY_EPOCHS='{CALC_BY_EPOCHS}', X_CNCT_CNTCTS={X_CNCT_CNTCTS}, X_CNCT_EPOCHS={X_CNCT_EPOCHS}\n")
    
    
    WITHIN_SESSION_PROCESS = NUM_SESSIONS == 1
    THIRD_SESSION = NUM_SESSIONS == 3
    if WITHIN_SESSION_PROCESS:
        MIN_TGAP, MAX_TGAP = 1, 1000
        #WITHIN_SESSION_SEGMENT_SIZE, WITHIN_SESSION_PAIR_IDX = 8, 1# 6, 1
        #WITHIN_SESSION_SEGMENT_SIZE, WITHIN_SESSION_PAIR_IDX = 3, 1
        #EPOCHS_TO_READ = 18
    else:
        #EPOCHS_TO_READ = 12
        #WITHIN_SESSION_SEGMENT_SIZE = 6#len(AVG_MANY_EPOCHS)
        pass
    EPOCHS_TO_READ = 12 
    
    PROCESS_RECALL = False

    # SAVE_CONTACT_LIST = False
    # USE_CONTACT_SELECTION_FROM_FILE = True
    # #CONTACT_SELECTION_FILE_NAME = 'C:/Users/menas/OneDrive/Desktop/openneuro/temp/contact_list_cntdwn_{}_{}'.format(MIN_TGAP, MAX_TGAP)
    # CONTACT_SELECTION_FILE_NAME = 'C:/Users/menas/OneDrive/Desktop/openneuro/temp/contact_list_cntdwn_3_5'        


    data_availability_obj = data_availability()
    # epoch_subsets = [[i*RAW_EPOCH_AVG, (i+1)*RAW_EPOCH_AVG-1] for i in range(int(EPOCHS_TO_READ / RAW_EPOCH_AVG))]
    # epoch_subsets = ['e{}-e{}'.format(i1, i2) for (i1, i2) in epoch_subsets]
    
    

    # prepare contact list
    # stage 1: find suitable contacts

    list_1C, subject_int_id = data_availability_obj.get_all_epoch_files_and_contacts(proc_type='gamma_c_60_160', event_list=['CNTDWN'], min_num_epochs=8)
    

    

    print('A')
        
    #list_1C, list_2C, list_1R, list_2R = list_1C[:1], list_2C[:1], list_1R[:1], list_2R[:1]
        
    contact_info = data_availability_obj.get_contact_info(list_1C)
    print('B')


    list_1C_full, contact_info_full = copy.copy(list_1C), copy.copy(contact_info)
    erased_folder_list = []
    slct_masks = dict()
    psth_set = dict({'ALL': dict(), 'HIGH_RESP': dict(), 'NON_RESP': dict()})

    regions, pwr_01, pwr_1, region_val_period, region_val_onset, cntct_val_period, cntct_val_onset, periodicity_frac, onset_frac, cntct_cnt = \
        [], [], [], [], [], [], [], [], [], []


    # create_region_legend_movie(np.array([[r + '-R', r + '-L'] for r in ALL_REGIONS]).flatten())
    # assert False
    resp_obj = response_classifier()

    for base_region in [str(r) for r in np.array([[r + '-R', r + '-L'] for r in ALL_REGIONS]).flatten()]:#RESPONSIVE_REGIONS + EXTENSION_REGIONS:#RESPONSIVE_REGIONS[8:9]:# + EXTENSION_REGIONS:#
        
        list_1C, contact_info = copy.copy(list_1C_full), copy.copy(contact_info_full)
        print('\n', base_region)

        #
        if SELECT_BY_REGION:
            region_list = [base_region]# + '-R', base_region + '-L']#['superiorparietal-R', 'superiorparietal-L']#early_list + mid_list
            _, contact_info = select_channels_by_regions(contact_info=contact_info, region_list=region_list)
            contact_info_imp = contact_info
        else:
            contact_info_imp = contact_info
        list_1C, _ = data_availability_obj.intersect_contact_list_and_contact_info(contact_list=list_1C, contact_info=contact_info_imp)
        #
        
        boundary_sec = np.arange(start=-5, stop=12+1e-6+3, step=0.01)#1/V_SAMP_PER_SEC)

        # read data
        if len(list_1C) == 0:
            print('XXXXX   NO CONTACTS FOR ', base_region)
            continue

        data_1C, cntct_mask, epoch_count = read_all_epoch_files_by_list(list_1C, norm_per_epoch=True,
                                                    boundary_sec=boundary_sec, random_shift=False, norm_baseline=[-5, 15])#[-0.5, -0.05])#

        # data_1C, cntct_mask = read_all_epoch_files_by_list(list_1C, first_epoch=0, last_epoch=EPOCHS_TO_READ, norm_per_epoch=True,
        #                                             boundary_sec=boundary_sec, random_shift=False, norm_baseline=[-5, 15])#[-0.5, -0.05])#
        print('C')


        data_1C = data_1C[:, cntct_mask, :]
        contact_info = [contact_info[i] for i in np.argwhere(cntct_mask).flatten().astype(int)]
        
        #epoch_count = np.array([epoch_count[i] for i in np.argwhere(cntct_mask).flatten().astype(int)]).astype(int)
        data_1C_per_contact_ave = adaptive_epoch_ave(data_1C, epoch_count, tgt_num_epochs=1)#4)
        epoch_count = epoch_count[cntct_mask]

        ave_for_regions = np.array([data_1C_per_contact_ave[0, i_cntct] * epoch_count[i_cntct] for i_cntct in range(epoch_count.size)]).sum(axis=0) / epoch_count.sum()
        ave_for_regions_full = np.copy(ave_for_regions)
        tmask = ((boundary_sec >= 0) * (boundary_sec < 10))
        tscale = boundary_sec[tmask]
        tmask = tmask[:ave_for_regions.size]
        ave_for_regions = ave_for_regions[tmask]
        #ave_for_regions = np.cos(tscale * 2 * np.pi)


        tfm = np.fft.fft(ave_for_regions)
        tfm = np.real(tfm * np.conj(tfm))[:int(tmask.size / 2)]
        fscale = np.linspace(start=0, stop=1 / np.diff(tscale[:2]), num=tfm.size + 1)[:-1]
        tfm[0] = 0
        tfm = tfm / np.linalg.norm(tfm)
        idx01 = np.argwhere(np.abs(fscale - 0.1).squeeze() < 1e-6).squeeze()
        idx1 = np.argwhere(np.abs(fscale - 1).squeeze() < 1e-6).squeeze()

        # now repeat for isolted contacts
        for i_cntct in range(data_1C_per_contact_ave.shape[1]):
            tfm = np.fft.fft(data_1C_per_contact_ave[0, i_cntct, tmask])
            tfm = np.real(tfm * np.conj(tfm))[:int(tmask.size / 2)]
            tfm[0] = 0
            tfm = tfm / np.linalg.norm(tfm)
            fig, ax = plt.subplots(3, 1, figsize=(9, 9))
            ax[0].plot(tscale, data_1C_per_contact_ave[0, i_cntct, tmask].squeeze())
            ax[0].set_ylabel('PSTH (linear)')
            ax[1].plot(tscale, np.log(data_1C_per_contact_ave[0, i_cntct, tmask].squeeze() + 1e-9).squeeze())
            ax[1].set_ylim((-0.3, 0.3))
            ax[1].set_ylabel('PSTH (log)')
            ax[2].plot(fscale, tfm)
            ax[2].scatter([fscale[idx01], fscale[idx1]], [tfm[idx01], tfm[idx1]], marker='*', c='r')
            ax[2].set_xlim((0, 2.25))
            ax[2].set_ylim((0, 1))#2 * max(tfm[idx01], tfm[idx1])))
            ax[2].set_ylabel('FFT (power)')
            #
            _, dtct, dtct_start, region_onset_val, region_periodicity_val = \
            contact_subset_by_periodicity(data_1C_per_contact_ave[0:1, i_cntct:i_cntct + 1], boundary_sec, 
                                          [contact_info[i_cntct]], 'ALL', gen_debug=False, show_only_positiove=True)
            fig.suptitle(contact_info[i_cntct]['name'] + '   onset: {} period: {}'.format(dtct_start, dtct))
            [ax_.grid(True) for ax_ in ax]

            if (tfm[idx01] > 0.65) or dtct_start:
                mysavefig(name='profile {}   onset-{} period-{}'.format(contact_info[i_cntct]['name'], dtct_start, dtct), subfolder=os.path.join('contact_profiling', base_region), fig=fig)
            plt.close('all')



        # using the old function
        from select_by_periodicity import contact_subset_by_periodicity

        _, _, _, dtct_start_val_, dtct_periodicity_val_ = \
            contact_subset_by_periodicity(ave_for_regions_full[np.newaxis, np.newaxis, :], boundary_sec, 
                                          [contact_info[0]], 'ALL', gen_debug=True, show_only_positiove=True)

        _, dtct, dtct_start, dtct_start_val_, dtct_periodicity_val_ = \
            contact_subset_by_periodicity(data_1C_per_contact_ave, boundary_sec, 
                                          contact_info, 'ALL', gen_debug=True, show_only_positiove=True)
        #print(dtct.sum(), dtct.mean(), dtct_start.sum(), dtct_start.mean())

        #
        dtct_negative, onset_value, periodic_value =\
            resp_obj.classify(data_1C_per_contact_ave, boundary_sec, contact_info, debug_sw=False)
        region_onset_val = onset_value.mean()
        region_periodicity_val = periodic_value.mean()
        #


        if not 'global_onset_dtcts' in locals():
            global_onset_dtcts = 0
        global_onset_dtcts += dtct_start.sum()
        print('>>> ', global_onset_dtcts, ' global onset detections')

        cntct_val_period.append(periodic_value)
        cntct_val_onset.append(onset_value)
        regions.append(base_region)
        pwr_01.append(tfm[idx01])
        pwr_1.append(tfm[idx1])
        region_val_period.append(region_periodicity_val)
        region_val_onset.append(region_onset_val)
        # periodicity_frac.append(dtct.mean())
        # onset_frac.append(dtct_start.mean())
        cntct_cnt.append(len(contact_info))

    
        fig, ax = plt.subplots(3, 1, figsize=(9, 9))
        ax[0].plot(tscale, ave_for_regions)
        ax[0].set_ylabel('PSTH (linear)')
        ax[1].plot(tscale, np.log(ave_for_regions + 1e-9))
        ax[1].set_ylim((-0.3, 0.1))
        ax[1].set_ylabel('PSTH (log)')
        ax[2].plot(fscale, tfm)
        ax[2].scatter([fscale[idx01], fscale[idx1]], [tfm[idx01], tfm[idx1]], marker='*', c='r')
        ax[2].set_xlim((0, 2.25))
        ax[2].set_ylim((0, 1))#2 * max(tfm[idx01], tfm[idx1])))
        ax[2].set_ylabel('FFT (power)')
        fig.suptitle(base_region)

        [ax_.grid(True) for ax_ in ax]

        mysavefig(name='profile {}'.format(base_region), subfolder='contact_profiling', fig=fig)
        plt.close('all')

        assert len(contact_info) == data_1C.shape[1]
        for i_cntct in range(len(contact_info)):
            info_ = contact_info[i_cntct]
            data_ = data_1C[:, i_cntct]
            data_ave = data_.mean()


    print('\n\n\n-------------------\n\n\n')
    for i_region, region in enumerate(regions):
        name_field_len = 25
        # name_field = ' ' * name_field_len
        # name_field[:len(region[:name_field_len])] = region[:name_field_len]
        name_field = region[:name_field_len] + ' ' * (name_field_len - len(region[:name_field_len]))
        print('{}  {}\t     {:7.6f}      {:7.6f}'.format(name_field, cntct_cnt[i_region], region_val_onset[i_region], region_val_period[i_region]))
    print('\n\n\n-------------------\n\n\n')

    # pwr_01 = np.array(pwr_01)
    # pwr_1 = np.array(pwr_1)
    # ord_01 = np.argsort(pwr_01)
    # ord_1 = np.argsort(pwr_1)

    # print('\nfor 0.1 Hz:\n')
    # for i in ord_01:
    #     print(regions[i], ' :\t', pwr_01[i])
    # print('\nfor 1 Hz:\n')
    # for i in ord_1:
    #     #print(regions[i], ' :\t', pwr_1[i])
    #     print('{} :\t 0.1Hz:  {:4.2f}\t 1Hz: {:4.2f}'.format(regions[i], pwr_01[i], pwr_1[i]))

    # # Fetch the Destrieux surface atlas (provides region names and vertex maps)
    # destrieux = datasets.fetch_atlas_surf_destrieux()

    # # Region names list (strings) and vertex maps for each hemisphere
    # region_names = destrieux['labels']
    # destrieux_left = destrieux['map_left']
    # destrieux_right = destrieux['map_right']

    # Z-score normalizing
    flatten_onset_vals, flatten_period_vals = np.zeros(0), np.zeros(0)
    for grp_onset_vals, grp_period_vals in zip(cntct_val_onset, cntct_val_period):
        flatten_onset_vals = np.concatenate((flatten_onset_vals, grp_onset_vals))
        flatten_period_vals = np.concatenate((flatten_period_vals, grp_period_vals))
    global_mue_onset = flatten_onset_vals.mean()
    global_sigma_onset = flatten_onset_vals.std()
    global_mue_period = flatten_period_vals.mean()
    global_sigma_period = flatten_period_vals.std()
    # override the per region values
    z_region_val_onset = np.zeros_like(region_val_onset)
    z_region_val_period = np.zeros_like(region_val_period)
    for i_region, (grp_onset_vals, grp_period_vals) in enumerate(zip(cntct_val_onset, cntct_val_period)):
        grp_onset_vals = (grp_onset_vals - global_mue_onset) / global_sigma_onset
        grp_period_vals = (grp_period_vals - global_mue_period) / global_sigma_period
        z_region_val_onset[i_region] = grp_onset_vals.mean()
        z_region_val_period[i_region] = grp_period_vals.mean()

    print('\n\n\n-------------------\n\nz-noralized values\n')
    for i_region, region in enumerate(regions):
        name_field_len = 25
        # name_field = ' ' * name_field_len
        # name_field[:len(region[:name_field_len])] = region[:name_field_len]
        name_field = region[:name_field_len] + ' ' * (name_field_len - len(region[:name_field_len]))
        print('{}  {}\t     {:7.6f}      {:7.6f}'.format(name_field, cntct_cnt[i_region], z_region_val_onset[i_region], z_region_val_period[i_region]))
    print('\n\n\n-------------------\n\n\n')

    visualizer_obj = visualizer()

    for view in ['lateral', 'medial']:#, 'dorsal', 'ventral']:
        visualizer_obj.visualize(regions=regions, values=cntct_cnt, fig_base_name='contact_count', view=view)
        print(view, 'contact count')
        #continue
        visualizer_obj.visualize(regions=regions, values=z_region_val_period, fig_base_name='periodicity indicator', view=view)
        print(view, 'periodicity indicator')
        visualizer_obj.visualize(regions=regions, values=z_region_val_onset, fig_base_name='onset indicator', view=view)
        print(view, 'onset indicator')
        visualizer_obj.visualize(regions=regions, values=np.array(region_val_onset) / np.array(region_val_period),
                                 fig_base_name='improvised P_div_o indicator', view=view)
        print(view, 'improvised P_div_o')
        # #
        # visualize_index_per_region(regions=regions, values=pwr_1, fig_base_name='power 1Hz plain', view=view)
        # # visualize_index_per_region(regions=regions, values=pwr_01, fig_base_name='power 0.1Hz plain', view=view)
        # visualize_index_per_region(regions=regions, values=region_val_period, fig_base_name='periodicity indicator', view=view)
        # visualize_index_per_region(regions=regions, values=region_val_onset, fig_base_name='onset indicator', view=view)
        # # visualize_index_per_region(regions=regions, values=periodicity_frac, fig_base_name='periodicity_frac', view=view)
        # # visualize_index_per_region(regions=regions, values=onset_frac, fig_base_name='onset_frac', view=view)
        # visualize_index_per_region(regions=regions, values=cntct_cnt, fig_base_name='contact_count', view=view)


    