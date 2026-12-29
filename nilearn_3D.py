

import numpy as np
import matplotlib.pyplot as plt
import os

from paths_and_constants import *

import mne
# from mne.viz import Brain
from nilearn import datasets, plotting[9]
from nilearn.surface import load_surf_mesh



##############################################################################
#                                                                            #
#      NILEARN SERVICE FUNCTION
#                                                                            #
##############################################################################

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
        



