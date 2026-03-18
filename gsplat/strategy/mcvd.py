"""Multi-View Consistent Densification (MCVD) strategy.

Implements VCD (multi-view consistent densification) and VCP (multi-view
consistent pruning) from:

    Ren et al., "FastGS: Fast Gaussian Splatting with Multi-View Consistency
    Densification and Pruning", arXiv:2511.04283, 2025.

All code is original, written against gsplat's Strategy API and the published
paper. No code from the FastGS repository was referenced or copied.

Note on VCD scoring architecture:
    FastGS fuses metric counting into its custom CUDA rasterizer via
    ``metric_map`` + ``atomicAdd`` during tile-based rasterization, resulting
    in 2 forward renders per VCD view (rasterize + metric). This
    implementation uses gsplat's stock rasterizer with a fused scoring
    pipeline: 1 batched render → 1 batched ``elliptical_footprint_counts``
    CUDA kernel → 1 batched ``fused_ssim`` call. All K views are processed
    without any Python-level per-view loop.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from typing_extensions import Literal

from fused_ssim import fused_ssim as _fused_ssim
from fused_ssim import FusedSSIMMap as _FusedSSIMMap

from .base import Strategy
from .ops import _multinomial_sample, duplicate, remove, reset_opa, split


@dataclass
class MCVDStrategy(Strategy):
    """Multi-view consistent densification and pruning strategy.

    Instead of the standard per-pixel gradient heuristic from 3DGS, this
    strategy renders K random training views and computes per-Gaussian
    importance scores based on loss-map overlap. Densification targets
    Gaussians that consistently cover high-error regions across views,
    while pruning removes those that contribute to photometric error.

    Args:
        num_views_vcd: Number of cameras sampled per VCD/VCP step.
        tau_densify: Minimum importance score to trigger densification.
        tau_prune: Pruning score threshold (normalized to [0, 1]).
        refine_every: Iterations between VCD/VCP evaluations.
        refine_start_iter: First iteration for VCD/VCP.
        refine_stop_iter: Last iteration for densification.
        grow_grad2d: Gradient threshold to gate densification.
        grow_scale3d: Scale boundary for split vs clone decision.
        prune_opacity_densify: Opacity floor during densification (Phase 1).
        prune_opacity_final: Opacity floor for post-refine and final VCP (Phase 2).
        vcp_lambda: SSIM weight in VCP photometric loss.
        reset_every: Periodic opacity reset interval during densification.
        cap_max: Maximum Gaussian count.
        absgrad: Use absolute gradients.
        verbose: Enable logging.
        key_for_gradient: Which variable to use for densification gradient.
    """

    num_views_vcd: int = 10
    tau_densify: float = 5.0
    tau_prune: float = 0.9
    refine_every: int = 500
    refine_start_iter: int = 500
    refine_stop_iter: int = 15_000
    grow_grad2d: float = 0.0002
    grow_scale3d: float = 0.001
    prune_opacity_densify: float = 0.005
    prune_opacity_final: float = 0.1
    vcp_lambda: float = 0.2
    cap_max: int = 1_000_000
    reset_every: int = 3000
    absgrad: bool = True
    verbose: bool = False
    key_for_gradient: Literal["means2d", "gradient_2dgs"] = "means2d"
    compact_box_beta: float = 0.5
    cb_tau_alpha: float = 1.0 / 255.0
    scoring_threshold_abs: float = 0.05
    scoring_scale: float = 0.5
    scoring_sh_degree: int = 1
    optim_step_interval_2: int = 32
    optim_step_interval_3: int = 64
    sh_step_interval: int = 16

    def should_step_optimizers(self, step: int, max_steps: int) -> Tuple[bool, bool]:
        """Return (should_step_main, should_step_sh) for this training step.

        Implements FastGS's progressive optimizer scheduling:
        - Phase 1 (before refine_stop_iter): every step, SH every sh_step_interval
        - Phase 2 (refine_stop_iter to 2/3 max_steps): every optim_step_interval_2
        - Phase 3 (after 2/3 max_steps): every optim_step_interval_3
        """
        phase2_start = self.refine_stop_iter
        phase3_start = int(max_steps * 2 / 3)

        if step <= phase2_start:
            return True, (step % self.sh_step_interval == 0)
        elif step <= phase3_start:
            interval = self.optim_step_interval_2
            return (step % interval == 0), (step % interval == 0)
        else:
            interval = self.optim_step_interval_3
            return (step % interval == 0), (step % interval == 0)

    def check_sanity(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
    ):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities"]:
            assert key in params, f"{key} is required in params but missing."

    def initialize_state(
        self, scene_scale: float = 1.0, **kwargs
    ) -> Dict[str, Any]:
        """Initialize running state.

        Args:
            scene_scale: Scale of the scene (used for split/clone boundary).
            **kwargs: Additional state entries. Pass ``runner=<Runner>`` to
                give VCD access to the training dataset and rasterization
                function at refine time.

        Returns:
            State dict with ``grad2d``, ``count``, ``scene_scale``, and any
            extra entries from *kwargs*.
        """
        state: Dict[str, Any] = {
            "grad2d": None,
            "count": None,
            "scene_scale": scene_scale,
        }
        state.update(kwargs)
        return state

    def step_pre_backward(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
        info: Dict[str, Any],
    ):
        assert (
            self.key_for_gradient in info
        ), "The 2D means of the Gaussians is required but missing."
        if info[self.key_for_gradient].requires_grad:
            info[self.key_for_gradient].retain_grad()

    def step_post_backward(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
        info: Dict[str, Any],
        packed: bool = False,
    ):
        if step >= self.refine_stop_iter:
            # Post-refine: only prune low-opacity on schedule
            if step % self.refine_every == 0:
                self._prune_post_refine(params, optimizers, state, step)
            # Final VCP pass every 3000 steps if runner available (FastGS Phase 2)
            if step % 3000 == 0 and state.get("runner") is not None:
                self._final_vcp_prune(
                    params, optimizers, state, step, state["runner"]
                )
            return

        self._update_state(params, state, info, packed=packed)

        if (
            step > self.refine_start_iter
            and step % self.refine_every == 0
        ):
            runner = state.get("runner")
            if runner is None:
                # Fall back to gradient-only densification if no runner
                n_dupli, n_split = self._grow_gs_gradient_only(
                    params, optimizers, state, step
                )
                if self.verbose:
                    print(
                        f"Step {step}: {n_dupli} duplicated, {n_split} split "
                        f"(gradient-only, no runner). "
                        f"Now {len(params['means'])} GSs."
                    )
            else:
                self._vcd_vcp_step(params, optimizers, state, step, runner)

            # Cap max Gaussians
            n_gs = len(params["means"])
            if n_gs > self.cap_max:
                n_excess = n_gs - self.cap_max
                self._prune_lowest_opacity(
                    params, optimizers, state, n_excess
                )
                if self.verbose:
                    print(
                        f"Step {step}: capped from {n_gs} to "
                        f"{len(params['means'])} GSs."
                    )

            # Periodic opacity reset (matching FastGS). This is intentionally more
            # aggressive than the 0.8 cap in _vcd_vcp_step and overrides it when
            # both fire on the same step, forcing Gaussians to re-prove their worth.
            if self.reset_every > 0 and step % self.reset_every == 0 and step > 0:
                reset_opa(params=params, optimizers=optimizers, state=state, value=0.01)
                if self.verbose:
                    print(f"Step {step}: opacity reset to 0.01")

            # Reset running stats
            state["grad2d"].zero_()
            state["count"].zero_()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_state(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        state: Dict[str, Any],
        info: Dict[str, Any],
        packed: bool = False,
    ):
        for key in [
            "width",
            "height",
            "n_cameras",
            "radii",
            "gaussian_ids",
            self.key_for_gradient,
        ]:
            assert key in info, f"{key} is required but missing."

        if self.absgrad:
            grads = info[self.key_for_gradient].absgrad.clone()
        else:
            grads = info[self.key_for_gradient].grad.clone()
        grads[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        grads[..., 1] *= info["height"] / 2.0 * info["n_cameras"]

        n_gaussian = len(list(params.values())[0])

        if state["grad2d"] is None:
            state["grad2d"] = torch.zeros(n_gaussian, device=grads.device)
        if state["count"] is None:
            state["count"] = torch.zeros(n_gaussian, device=grads.device)

        if packed:
            gs_ids = info["gaussian_ids"]
        else:
            sel = (info["radii"] > 0.0).all(dim=-1)
            gs_ids = torch.where(sel)[1]
            grads = grads[sel]

        state["grad2d"].index_add_(0, gs_ids, grads.norm(dim=-1))
        state["count"].index_add_(
            0, gs_ids, torch.ones_like(gs_ids, dtype=torch.float32)
        )

    @torch.no_grad()
    def _vcd_vcp_step(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
        runner,
    ):
        """Run one round of VCD (densify) + VCP (prune)."""
        from gsplat.rendering import rasterization

        device = params["means"].device
        N = len(params["means"])
        K = min(self.num_views_vcd, len(runner.trainset))

        # Sample K random training views
        indices = torch.randperm(len(runner.trainset))[:K].tolist()

        # Prefetch all K views
        views: List[Dict[str, Any]] = [runner.trainset[idx] for idx in indices]

        # Check if all views share the same resolution for batching
        sizes = [(v["image"].shape[0], v["image"].shape[1]) for v in views]
        can_batch = len(set(sizes)) == 1

        # Prepare Gaussian params once
        quats_norm = F.normalize(params["quats"], dim=-1)
        scales_exp = torch.exp(params["scales"])
        opacities_sig = torch.sigmoid(params["opacities"].flatten())
        colors = (
            torch.cat(
                [params["sh0"], params.get("shN", params.get("colors", torch.zeros(N, 0, 3, device=device)))],
                dim=1,
            ) if "sh0" in params else params["colors"]
        )
        sh_degree = runner.cfg.sh_degree if hasattr(runner.cfg, "sh_degree") else None

        importance_scores = torch.zeros(N, device=device)
        vcp_scores = torch.zeros(N, device=device)

        if can_batch:
            # --- Batched path: fully vectorized, no per-view Python loop ---
            H, W = sizes[0]
            H_s = max(1, int(H * self.scoring_scale))
            W_s = max(1, int(W * self.scoring_scale))
            gt_images = torch.stack(
                [v["image"].to(device).float() / 255.0 for v in views]
            )  # [K, H, W, 3]
            # Downsample GT to scoring resolution
            if H_s != H or W_s != W:
                gt_images = F.interpolate(
                    gt_images.permute(0, 3, 1, 2), size=(H_s, W_s),
                    mode='bilinear', align_corners=False
                ).permute(0, 2, 3, 1)
            camtoworlds = torch.stack(
                [v["camtoworld"].to(device) for v in views]
            )  # [K, 4, 4]
            Ks_cam = torch.stack(
                [v["K"].to(device) for v in views]
            )  # [K, 3, 3]
            # Scale intrinsics to scoring resolution
            Ks_s = Ks_cam.clone()
            Ks_s[:, :2, :] *= self.scoring_scale
            viewmats = torch.linalg.inv(camtoworlds)  # [K, 4, 4]

            scoring_sh = min(self.scoring_sh_degree, sh_degree) if sh_degree is not None else sh_degree
            renders, _, render_info = rasterization(
                means=params["means"],
                quats=quats_norm,
                scales=scales_exp,
                opacities=opacities_sig,
                colors=colors,
                viewmats=viewmats,
                Ks=Ks_s,
                width=W_s,
                height=H_s,
                sh_degree=scoring_sh,
                absgrad=False,
                packed=False,
                compact_box_beta=self.compact_box_beta,
                cb_tau_alpha=self.cb_tau_alpha,
            )
            # renders: [K, H_s, W_s, 3], render_info keys: [K, N, ...]
            all_means2d = render_info[self.key_for_gradient]  # [K, N, 2]
            all_radii = render_info["radii"]  # [K, N, 2]
            all_conics = render_info["conics"]  # [K, N, 3]

            # 1. Fused loss map: bilateral grid correction + L1 + binarize
            baked_grids = None
            if hasattr(runner, "bake_color_grid"):
                frame_ids = [v.get("image_id", indices[k]) for k, v in enumerate(views)]
                baked_grids = runner.bake_color_grid(frame_ids, device)

            from gsplat.cuda._wrapper import loss_map_generation
            masks = loss_map_generation(
                renders[..., :3], gt_images, baked_grids, self.scoring_threshold_abs
            )  # [K, H_s, W_s] bool

            # 2. Visibility per view [K, N]
            if all_radii.dim() == 3:
                visible = all_radii.max(dim=-1).values > 0  # [K, N]
            else:
                visible = all_radii > 0  # [K, N]

            # 3. Single batched footprint kernel call
            from gsplat.cuda._wrapper import elliptical_footprint_counts_batched

            counts = elliptical_footprint_counts_batched(
                all_means2d, all_conics, masks, visible,
                mahal_cutoff=9.0,
            )  # [K, N]

            # 4. VCD importance: sum of footprint counts across K views
            importance_scores = counts.sum(dim=0)  # [N]

            # 5. VCP: per-image photometric error (batched SSIM + L1)
            all_rendered_bchw = renders.permute(0, 3, 1, 2)  # [K, 3, H, W]
            all_gt_bchw = gt_images.permute(0, 3, 1, 2)  # [K, 3, H, W]

            l1_losses = (renders - gt_images).abs().mean(dim=(-3, -2, -1))  # [K]

            _C1 = 0.01 ** 2
            _C2 = 0.03 ** 2
            # train=False: skip gradient buffers since this runs under @torch.no_grad()
            ssim_map = _FusedSSIMMap.apply(
                _C1, _C2, all_rendered_bchw.contiguous(),
                all_gt_bchw, "valid", False,
            )  # [K, C, H', W']
            ssim_vals = ssim_map.mean(dim=(-3, -2, -1))  # [K]

            photo_errors = (
                (1.0 - self.vcp_lambda) * l1_losses
                + self.vcp_lambda * (1.0 - ssim_vals)
            )  # [K]

            # 6. VCP scores: counts weighted by photo error, summed across views
            vcp_scores = (counts * photo_errors.unsqueeze(1)).sum(dim=0)  # [N]
        else:
            # --- Serial path: one rasterization per view (mixed resolutions) ---
            for k, idx in enumerate(indices):
                data = views[k]
                gt_image = data["image"].to(device).float() / 255.0
                camtoworlds = data["camtoworld"].to(device).unsqueeze(0)
                Ks_cam = data["K"].to(device).unsqueeze(0)
                H, W = gt_image.shape[:2]
                H_s = max(1, int(H * self.scoring_scale))
                W_s = max(1, int(W * self.scoring_scale))

                # Downsample GT to scoring resolution
                if H_s != H or W_s != W:
                    gt_image = F.interpolate(
                        gt_image.unsqueeze(0).permute(0, 3, 1, 2), size=(H_s, W_s),
                        mode='bilinear', align_corners=False
                    ).permute(0, 2, 3, 1).squeeze(0)
                # Scale intrinsics
                Ks_s = Ks_cam.clone()
                Ks_s[:, :2, :] *= self.scoring_scale

                scoring_sh = min(self.scoring_sh_degree, sh_degree) if sh_degree is not None else sh_degree
                renders, _, render_info = rasterization(
                    means=params["means"],
                    quats=quats_norm,
                    scales=scales_exp,
                    opacities=opacities_sig,
                    colors=colors,
                    viewmats=torch.linalg.inv(camtoworlds),
                    Ks=Ks_s,
                    width=W_s,
                    height=H_s,
                    sh_degree=scoring_sh,
                    absgrad=False,
                    packed=False,
                    compact_box_beta=self.compact_box_beta,
                    cb_tau_alpha=self.cb_tau_alpha,
                )
                rendered = renders[0]

                importance_scores, vcp_scores = self._score_view(
                    rendered, gt_image,
                    render_info[self.key_for_gradient][0],
                    render_info["radii"][0],
                    render_info["conics"][0],
                    H_s, W_s, N, importance_scores, vcp_scores,
                )

        # Average importance across views
        importance_scores /= K

        # --- VCD: densify ---
        count = state["count"]
        grads = state["grad2d"] / count.clamp_min(1)

        is_important = importance_scores > self.tau_densify
        is_grad_high = grads > self.grow_grad2d
        densify_mask = is_important & is_grad_high

        is_small = (
            torch.exp(params["scales"]).max(dim=-1).values
            <= self.grow_scale3d * state["scene_scale"]
        )

        is_dupli = densify_mask & is_small
        is_split = densify_mask & ~is_small

        n_dupli = is_dupli.sum().item()
        n_split = is_split.sum().item()

        if n_dupli > 0:
            duplicate(
                params=params, optimizers=optimizers,
                state=state, mask=is_dupli,
            )

        is_split = torch.cat([
            is_split,
            torch.zeros(n_dupli, dtype=torch.bool, device=device),
        ])

        if n_split > 0:
            split(
                params=params, optimizers=optimizers,
                state=state, mask=is_split,
            )

        if self.verbose:
            print(
                f"Step {step}: VCD — {n_dupli} duplicated, {n_split} split. "
                f"Now {len(params['means'])} GSs."
            )

        # --- VCP: weighted pruning among opacity/size candidates (FastGS Phase 1) ---
        n_gs = len(params["means"])
        n_new = n_gs - len(vcp_scores)
        if n_new > 0:
            vcp_scores = torch.cat([
                vcp_scores,
                torch.zeros(n_new, device=device),
            ])

        # Min-max normalize VCP scores (global, matching FastGS)
        s_min, s_max = vcp_scores.min(), vcp_scores.max()
        if s_max - s_min > 1e-8:
            pruning_score = (vcp_scores - s_min) / (s_max - s_min)
        else:
            pruning_score = torch.zeros_like(vcp_scores)

        # Identify standard prune candidates (low opacity, oversized)
        opacities_sig_cur = torch.sigmoid(params["opacities"].flatten())
        prune_candidates = opacities_sig_cur < self.prune_opacity_densify
        big_scale = (
            torch.exp(params["scales"]).max(dim=-1).values
            > 0.1 * state["scene_scale"]
        )
        prune_candidates = prune_candidates | big_scale

        to_remove = prune_candidates.sum().item()
        remove_budget = int(0.5 * to_remove)

        if remove_budget > 0:
            # Weight by inverted VCP score: high VCP → more likely removed
            scores = 1.0 - pruning_score
            weights = 1.0 / (1e-6 + scores)
            weights[~prune_candidates] = 0.0  # only sample from candidates

            n_nonzero = (weights > 0).sum().item()
            remove_budget = min(remove_budget, n_nonzero)

            if remove_budget > 0:
                sampled = _multinomial_sample(weights, remove_budget, replacement=False)
                final_mask = torch.zeros(n_gs, dtype=torch.bool, device=device)
                final_mask[sampled] = True

                n_prune = final_mask.sum().item()
                if n_prune > 0:
                    remove(
                        params=params, optimizers=optimizers,
                        state=state, mask=final_mask,
                    )
                    if self.verbose:
                        print(
                            f"Step {step}: VCP — {n_prune} pruned "
                            f"(of {to_remove} candidates). "
                            f"Now {len(params['means'])} GSs."
                        )

        # Reset opacities (matching FastGS: cap at 0.8 after densification)
        reset_opa(params=params, optimizers=optimizers, state=state, value=0.8)

    def _score_view(
        self,
        rendered: Tensor,
        gt_image: Tensor,
        means2d: Tensor,
        radii: Tensor,
        conics: Tensor,
        H: int,
        W: int,
        N: int,
        importance_scores: Tensor,
        vcp_scores: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Score a single view for VCD importance and VCP photometric error."""
        # --- VCD: compute importance score ---
        residual = (rendered - gt_image).abs().mean(dim=-1)  # [H, W]
        mask = residual > self.scoring_threshold_abs  # [H, W] bool

        # Per-Gaussian elliptical footprint overlap with mask
        if radii.dim() == 2:
            radii_max = radii.max(dim=-1).values
        else:
            radii_max = radii

        visible = radii_max > 0
        counts = None
        if visible.any():
            from gsplat.cuda._wrapper import elliptical_footprint_counts

            counts = elliptical_footprint_counts(
                means2d[visible],  # [V, 2]
                conics[visible],   # [V, 3]
                mask,              # [H, W] bool
                mahal_cutoff=9.0,
            )

            importance_scores[visible] += counts

        # --- VCP: compute photometric error score ---
        l1_loss = (rendered - gt_image).abs().mean()
        rendered_bchw = rendered.unsqueeze(0).permute(0, 3, 1, 2)
        gt_bchw = gt_image.unsqueeze(0).permute(0, 3, 1, 2)
        ssim_val = _fused_ssim(rendered_bchw, gt_bchw, padding="valid")
        photo_error = (
            (1.0 - self.vcp_lambda) * l1_loss
            + self.vcp_lambda * (1.0 - ssim_val)
        )

        if visible.any() and counts is not None:
            vcp_scores[visible] += counts * photo_error

        return importance_scores, vcp_scores

    @torch.no_grad()
    def _prune_post_refine(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
    ):
        """Post-refine pruning: remove low-opacity Gaussians."""
        is_prune = torch.sigmoid(params["opacities"].flatten()) < self.prune_opacity_final
        n_prune = is_prune.sum().item()
        if n_prune > 0:
            remove(params=params, optimizers=optimizers, state=state, mask=is_prune)
            if self.verbose:
                print(
                    f"Step {step}: post-refine prune — {n_prune} removed. "
                    f"Now {len(params['means'])} GSs."
                )

    @torch.no_grad()
    def _final_vcp_prune(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
        runner,
    ):
        """Final VCP pruning (FastGS Phase 2): score K views and prune
        Gaussians with pruning_score > 0.9 OR opacity < threshold."""
        from gsplat.rendering import rasterization

        device = params["means"].device
        N = len(params["means"])
        K = min(self.num_views_vcd, len(runner.trainset))

        indices = torch.randperm(len(runner.trainset))[:K].tolist()
        views = [runner.trainset[idx] for idx in indices]

        quats_norm = F.normalize(params["quats"], dim=-1)
        scales_exp = torch.exp(params["scales"])
        opacities_sig = torch.sigmoid(params["opacities"].flatten())
        colors = (
            torch.cat(
                [params["sh0"], params.get("shN", params.get("colors", torch.zeros(N, 0, 3, device=device)))],
                dim=1,
            ) if "sh0" in params else params["colors"]
        )
        sh_degree = runner.cfg.sh_degree if hasattr(runner.cfg, "sh_degree") else None

        vcp_scores = torch.zeros(N, device=device)

        for k, idx in enumerate(indices):
            data = views[k]
            gt_image = data["image"].to(device).float() / 255.0
            camtoworlds = data["camtoworld"].to(device).unsqueeze(0)
            Ks_cam = data["K"].to(device).unsqueeze(0)
            H, W = gt_image.shape[:2]
            H_s = max(1, int(H * self.scoring_scale))
            W_s = max(1, int(W * self.scoring_scale))

            if H_s != H or W_s != W:
                gt_image = F.interpolate(
                    gt_image.unsqueeze(0).permute(0, 3, 1, 2), size=(H_s, W_s),
                    mode='bilinear', align_corners=False
                ).permute(0, 2, 3, 1).squeeze(0)
            Ks_s = Ks_cam.clone()
            Ks_s[:, :2, :] *= self.scoring_scale

            scoring_sh = min(self.scoring_sh_degree, sh_degree) if sh_degree is not None else sh_degree
            renders, _, render_info = rasterization(
                means=params["means"],
                quats=quats_norm,
                scales=scales_exp,
                opacities=opacities_sig,
                colors=colors,
                viewmats=torch.linalg.inv(camtoworlds),
                Ks=Ks_s,
                width=W_s,
                height=H_s,
                sh_degree=scoring_sh,
                absgrad=False,
                packed=False,
                compact_box_beta=self.compact_box_beta,
                cb_tau_alpha=self.cb_tau_alpha,
            )
            rendered = renders[0]

            # Score this view for VCP (reuse _score_view with dummy importance)
            dummy_importance = torch.zeros(N, device=device)
            _, vcp_scores = self._score_view(
                rendered, gt_image,
                render_info[self.key_for_gradient][0],
                render_info["radii"][0],
                render_info["conics"][0],
                H_s, W_s, N, dummy_importance, vcp_scores,
            )

        # Min-max normalize VCP scores
        s_min, s_max = vcp_scores.min(), vcp_scores.max()
        if s_max - s_min > 1e-8:
            pruning_score = (vcp_scores - s_min) / (s_max - s_min)
        else:
            pruning_score = torch.zeros_like(vcp_scores)

        # Prune: high VCP score OR low opacity
        opacities_cur = torch.sigmoid(params["opacities"].flatten())
        prune_mask = (opacities_cur < self.prune_opacity_final) | (pruning_score > self.tau_prune)

        n_prune = prune_mask.sum().item()
        if n_prune > 0:
            remove(params=params, optimizers=optimizers, state=state, mask=prune_mask)
            if self.verbose:
                print(
                    f"Step {step}: final VCP — {n_prune} pruned. "
                    f"Now {len(params['means'])} GSs."
                )

    @torch.no_grad()
    def _prune_lowest_opacity(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        n_excess: int,
    ):
        """Remove the n_excess lowest-opacity Gaussians."""
        opacities = torch.sigmoid(params["opacities"].flatten())
        _, indices = opacities.sort()
        mask = torch.zeros(len(opacities), dtype=torch.bool, device=opacities.device)
        mask[indices[:n_excess]] = True
        remove(params=params, optimizers=optimizers, state=state, mask=mask)

    @torch.no_grad()
    def _grow_gs_gradient_only(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
    ) -> Tuple[int, int]:
        """Fallback: gradient-only densification (same as DefaultStrategy)."""
        count = state["count"]
        grads = state["grad2d"] / count.clamp_min(1)
        device = grads.device

        is_grad_high = grads > self.grow_grad2d
        is_small = (
            torch.exp(params["scales"]).max(dim=-1).values
            <= self.grow_scale3d * state["scene_scale"]
        )
        is_dupli = is_grad_high & is_small
        n_dupli = is_dupli.sum().item()

        is_split = is_grad_high & ~is_small
        n_split = is_split.sum().item()

        if n_dupli > 0:
            duplicate(
                params=params, optimizers=optimizers,
                state=state, mask=is_dupli,
            )

        is_split = torch.cat([
            is_split,
            torch.zeros(n_dupli, dtype=torch.bool, device=device),
        ])

        if n_split > 0:
            split(
                params=params, optimizers=optimizers,
                state=state, mask=is_split,
            )

        return n_dupli, n_split
