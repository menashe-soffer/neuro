import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
import struct

import mne
from nilearn import datasets
from nilearn.surface import load_surf_mesh
import nibabel.freesurfer as fsio

from paths_and_constants import FIG_FOLDER

FLAT_SURF_DIR = "/apps/easybd/easybuild/amd/software/FreeSurfer/7.4.1-centos8_x86_64/subjects/fsaverage/surf"

def load_patch_flat_xy(patch_path, n_verts):
    patch = mne.read_surface_patch(patch_path)
    xy = np.full((n_verts, 2), np.nan, dtype=float)
    for entry in patch:
        v = int(entry["vnum"])
        if 0 <= v < n_verts:
            xy[v, 0] = entry["x"]
            xy[v, 1] = entry["y"]
    return xy




def _sphere_to_flat_xy(coords, hemi, mode="mollweide"):
    coords = np.asarray(coords, dtype=np.float64)
    r = np.linalg.norm(coords, axis=1, keepdims=True)
    u = coords / np.maximum(r, 1e-12)

    lon = np.arctan2(u[:, 1], u[:, 0])
    lat = np.arcsin(np.clip(u[:, 2], -1.0, 1.0))

    if mode == "mollweide":
        pole_mask = np.isclose(np.abs(lat), np.pi / 2, atol=1e-7)
        theta = np.where(pole_mask, lat, lat.copy())

        # Solve 2*theta + sin(2*theta) = pi*sin(lat) away from the poles
        active = ~pole_mask
        t = theta[active]
        rhs = np.pi * np.sin(lat[active])
        for _ in range(8):
            denom = 2.0 + 2.0 * np.cos(2.0 * t)
            # Guard against near-zero derivative steps
            step = np.where(
                np.abs(denom) > 1e-12,
                (2.0 * t + np.sin(2.0 * t) - rhs) / denom,
                0.0,
            )
            t = np.clip(t - step, -np.pi / 2, np.pi / 2)
        theta[active] = t

        x = (2.0 * np.sqrt(2.0) / np.pi) * lon * np.cos(theta)
        y = np.sqrt(2.0) * np.sin(theta)
    else:
        x, y = lon, lat

    span_x = np.nanmax(x) - np.nanmin(x)
    if hemi == "lh":
        x = x - span_x * 0.65
    else:
        x = x + span_x * 0.65

    return np.column_stack([x, y])



class visualizer:


    @staticmethod
    def _load_patch_flat_xy(patch_path, n_verts):
        xy = np.full((n_verts, 2), np.nan, dtype=np.float64)
        mask = np.zeros(n_verts, dtype=bool)

        with open(patch_path, "rb") as f:
            header = f.read(8)
            if len(header) < 8:
                raise ValueError(f"Truncated patch header in {patch_path}")
            ver, n_patch = struct.unpack(">ii", header)
            if ver != -1:
                raise ValueError(f"Unsupported patch version {ver} in {patch_path}")

            data = f.read(n_patch * 16)
            if len(data) < n_patch * 16:
                raise ValueError(f"Truncated patch records in {patch_path}")

        # Each record is (int32 vnum, float32 x, float32 y, float32 z) in big-endian
        rec_dtype = np.dtype([
            ("vnum", ">i4"),
            ("x", ">f4"),
            ("y", ">f4"),
            ("z", ">f4"),
        ])
        recs = np.frombuffer(data, dtype=rec_dtype)
        vnums = recs["vnum"].astype(np.int64) & 0x7FFFFFFF
        valid = (vnums >= 0) & (vnums < n_verts)

        xy[vnums[valid], 0] = recs["x"][valid]
        xy[vnums[valid], 1] = recs["y"][valid]
        mask[vnums[valid]] = True
        return xy, mask


    def __init__(self, flat_dir=None):

        fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
        subjects_dir = fs_dir.parent
        self.subject = "fsaverage"
        self.fsaverage = datasets.fetch_surf_fsaverage(self.subject)
        self.labels = mne.read_labels_from_annot(self.subject, parc="aparc", subjects_dir=subjects_dir)

        self.coords_lh, self.faces_lh = load_surf_mesh(self.fsaverage.pial_left)
        self.coords_rh, self.faces_rh = load_surf_mesh(self.fsaverage.pial_right)

        # Prefer real FreeSurfer flat meshes if available; otherwise project sphere
        lh_flat_path = os.path.join(flat_dir, "lh.flat") if flat_dir else os.path.join(subjects_dir, self.subject, "surf", "lh.flat")
        rh_flat_path = os.path.join(flat_dir, "rh.flat") if flat_dir else os.path.join(subjects_dir, self.subject, "surf", "rh.flat")

        fs_surf_dir = (
            flat_dir
            if flat_dir
            else "/apps/easybd/easybuild/amd/software/FreeSurfer/7.4.1-centos8_x86_64/subjects/fsaverage/surf"
        )
        lh_patch_path = os.path.join(fs_surf_dir, "lh.cortex.patch.flat")
        rh_patch_path = os.path.join(fs_surf_dir, "rh.cortex.patch.flat")

        if os.path.exists(lh_patch_path) and os.path.exists(rh_patch_path):
            self.xy_lh, self.patch_mask_lh = self._load_patch_flat_xy(
                lh_patch_path, len(self.coords_lh)
            )
            self.xy_rh, self.patch_mask_rh = self._load_patch_flat_xy(
                rh_patch_path, len(self.coords_rh)
            )
            self.is_true_flat = True
            needs_layout_shift = True

        elif os.path.exists(lh_flat_path) and os.path.exists(rh_flat_path):
            self.xy_lh, _ = fsio.read_geometry(lh_flat_path)
            self.xy_rh, _ = fsio.read_geometry(rh_flat_path)
            self.xy_lh = self.xy_lh[:, :2]
            self.xy_rh = self.xy_rh[:, :2]
            self.patch_mask_lh = np.ones(len(self.coords_lh), dtype=bool)
            self.patch_mask_rh = np.ones(len(self.coords_rh), dtype=bool)
            self.is_true_flat = True
            needs_layout_shift = True

        else:
            sphere_lh, _ = load_surf_mesh(self.fsaverage.sphere_left)
            sphere_rh, _ = load_surf_mesh(self.fsaverage.sphere_right)
            self.xy_lh = _sphere_to_flat_xy(sphere_lh, "lh", mode="mollweide")
            self.xy_rh = _sphere_to_flat_xy(sphere_rh, "rh", mode="mollweide")
            self.patch_mask_lh = np.ones(len(self.coords_lh), dtype=bool)
            self.patch_mask_rh = np.ones(len(self.coords_rh), dtype=bool)
            self.is_true_flat = False
            needs_layout_shift = False

        # Place RH patch to the right of LH patch so they don't overlap
        if needs_layout_shift:
            lh_min_x, lh_max_x = np.nanmin(self.xy_lh[:, 0]), np.nanmax(self.xy_lh[:, 0])
            rh_min_x = np.nanmin(self.xy_rh[:, 0])
            gap = (lh_max_x - lh_min_x) * 0.12
            rh_shift = (lh_max_x + gap) - rh_min_x
            self.xy_rh[:, 0] = self.xy_rh[:, 0] + rh_shift
    

    def sanity_check(self):

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, name, xy, mask in [
            (axes[0], "lh", self.xy_lh, self.patch_mask_lh),
            (axes[1], "rh", self.xy_rh, self.patch_mask_rh),
        ]:
            pts = xy[mask]
            ax.scatter(pts[:, 0], pts[:, 1], s=0.2, c="k")
            ax.set_aspect("equal")
            ax.set_title(f"{name}: n={mask.sum()}, x=[{np.nanmin(pts[:,0]):.1f}, {np.nanmax(pts[:,0]):.1f}]")
        plt.tight_layout()
        #plt.savefig("/tmp/patch_scatter.png", dpi=150)
        plt.savefig(os.path.join(FIG_FOLDER, 'patch_scatter.png'), dpi=150)



    def visualize(self, regions, values, fig_base_name="brain map", view="flat", symmetric=True):#, max_edge_quantile=0.995, edge_mult=3.0):

        view="flat"
        values = np.asarray(values, dtype=float)
        stat_lh = np.full(len(self.coords_lh), np.nan)
        stat_rh = np.full(len(self.coords_rh), np.nan)

        label_items = []  # (hemi, text, x, y)
        region_to_val = {r: v for r, v in zip(regions, values)}

        for label in self.labels:
            norm_name = label.name.replace("-rh", "-R").replace("-lh", "-L")
            if norm_name not in region_to_val:
                continue
            val = region_to_val[norm_name]
            if label.hemi == "lh":
                stat_lh[label.vertices] = val
                xy = np.nanmean(self.xy_lh[label.vertices], axis=0)
                label_items.append(("lh", norm_name, xy[0], xy[1]))
            elif label.hemi == "rh":
                stat_rh[label.vertices] = val
                xy = np.nanmean(self.xy_rh[label.vertices], axis=0)
                label_items.append(("rh", norm_name, xy[0], xy[1]))

        if symmetric:
            lim = float(np.nanmax(np.abs(values))) if values.size else 1.0
            vmin, vmax = -lim, lim
        else:
            vmin, vmax = float(np.nanmin(values)), float(np.nanmax(values))

        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap = plt.get_cmap("coolwarm").copy()
        cmap.set_bad(color="#e6e6e6")

        fig, ax = plt.subplots(figsize=(14, 6))

        for xy, mask, faces, stat in [
            (self.xy_lh, self.patch_mask_lh, self.faces_lh, stat_lh),
            (self.xy_rh, self.patch_mask_rh, self.faces_rh, stat_rh),
        ]:
            finite_xy = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
            keep = np.all(mask[faces] & finite_xy[faces], axis=1)
            faces_sub = faces[keep]
            if faces_sub.size == 0:
                continue

            p0, p1, p2 = xy[faces_sub[:, 0]], xy[faces_sub[:, 1]], xy[faces_sub[:, 2]]
            e0 = np.linalg.norm(p1 - p0, axis=1)
            e1 = np.linalg.norm(p2 - p1, axis=1)
            e2 = np.linalg.norm(p0 - p2, axis=1)
            max_edge = np.maximum.reduce([e0, e1, e2])

            # Cut triangles that stretch across flatmap slits/seams
            med_edge = np.median(max_edge)
            faces_sub = faces_sub[max_edge <= med_edge * 6.0]

            with np.errstate(invalid="ignore"):
                face_vals = np.nanmean(stat[faces_sub], axis=1)

            coll = PolyCollection(
                xy[faces_sub], array=face_vals, cmap=cmap, norm=norm,
                edgecolors="none", linewidths=0, antialiased=False,
            )
            ax.add_collection(coll)

        for hemi, text, x, y in label_items:
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            ax.text(
                x, y, text, fontsize=4, ha="center", va="center", color="black",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.65),
            )

        for label, xy, mask in [
                    ("Left", self.xy_lh, self.patch_mask_lh),
                    ("Right", self.xy_rh, self.patch_mask_rh),
                ]:
                    pts = xy[mask & np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])]
                    if pts.size == 0:
                        continue
                    cx = 0.5 * (np.nanmin(pts[:, 0]) + np.nanmax(pts[:, 0]))
                    bot_y = np.nanmin(pts[:, 1])
                    dy = (np.nanmax(pts[:, 1]) - np.nanmin(pts[:, 1])) * 0.03
                    ax.text(cx, bot_y - dy, label, ha="center", va="bottom", fontsize=9)#, fontweight="bold")

        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{fig_base_name} ({'flat' if self.is_true_flat else 'spherical 2D'})")

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.75, pad=0.02)
        cbar.ax.tick_params(labelsize=8)

        os.makedirs(FIG_FOLDER, exist_ok=True)
        out_path = os.path.join(FIG_FOLDER, f"{fig_base_name} {view}.pdf")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

