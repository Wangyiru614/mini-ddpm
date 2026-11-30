"""DDPM forward diffusion and mathematically correct respaced sampling."""
import math

import torch


TIME_SPACINGS = ('uniform', 'quadratic', 'sqrt', 'cosine', 'logsnr')


def predict_noise(model, noisy, time, class_labels=None, guidance_scale=1.0):
    if class_labels is None or guidance_scale == 0:
        return model(noisy, time)
    conditional = model(noisy, time, class_labels)
    if guidance_scale == 1:
        return conditional
    unconditional = model(noisy, time)
    return unconditional + guidance_scale * (conditional - unconditional)


class Diffusion:
    def __init__(self, timesteps=1000, device='cpu'):
        if timesteps < 2:
            raise ValueError('timesteps must be >= 2')
        self.timesteps = timesteps
        # Index 0 is paper time 1; clean data uses the sentinel index -1.
        # Float64 avoids cancellation in 1-alpha_t at the nearly clean endpoint.
        # Only scalar coefficients use float64; images/network remain float32.
        self.betas = torch.linspace(1e-4, 0.02, timesteps, device=device, dtype=torch.float64)
        self.alphas = 1 - self.betas
        self.alpha_bars = self.alphas.cumprod(0)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        a = self.alpha_bars[t].to(x0.dtype).view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def sampling_times(self, steps, spacing='uniform'):
        if not 1 <= steps <= self.timesteps:
            raise ValueError('steps must be between 1 and timesteps')
        if spacing not in TIME_SPACINGS:
            raise ValueError(f'spacing must be one of {TIME_SPACINGS}')
        # Exactly steps network calls, always beginning at the trained terminal time.
        # Preserve the original uniform timeline, including its rounding, exactly.
        if spacing == 'uniform' or steps == 1:
            return torch.linspace(self.timesteps - 1, 0, steps).round().long().tolist()
        u = torch.linspace(0, 1, steps, dtype=torch.float64)
        if spacing == 'quadratic':
            desired = (self.timesteps - 1) * u.square()
        elif spacing == 'sqrt':
            desired = (self.timesteps - 1) * u.sqrt()
        elif spacing == 'cosine':
            desired = (self.timesteps - 1) * (1 - torch.cos(torch.pi * u)) / 2
        else:
            # Redistribute calls using the existing trained schedule; do not change betas.
            alpha = self.alpha_bars.detach().cpu()
            limits = torch.finfo(alpha.dtype)
            alpha = alpha.clamp(limits.tiny, 1 - limits.eps)
            negative_log_snr = torch.log1p(-alpha) - alpha.log()
            targets = negative_log_snr[0] + u * (negative_log_snr[-1] - negative_log_snr[0])
            upper = torch.searchsorted(negative_log_snr, targets).clamp(1, self.timesteps - 1)
            lower = upper - 1
            fraction = ((targets - negative_log_snr[lower]) /
                        (negative_log_snr[upper] - negative_log_snr[lower]))
            desired = lower.to(torch.float64) + fraction
        # Integer rounding can repeat times near dense endpoints. Reserve one slot
        # for every remaining call to keep both endpoints and exactly `steps` calls.
        ascending = []
        for i, target in enumerate(desired.round().long().tolist()):
            lower = ascending[-1] + 1 if ascending else 0
            upper = self.timesteps - 1 - (steps - 1 - i)
            ascending.append(min(max(target, lower), upper))
        return ascending[::-1]

    def posterior(self, xt, x0_prediction, t, s):
        """q(x_s | x_t, x0), for any s<t. s=-1 is the clean endpoint.

        Use the effective forward alpha alpha_bar[t]/alpha_bar[s]. Applying
        adjacent-step DDPM coefficients to skipped steps would be incorrect.
        """
        at = self.alpha_bars[t]
        a_s = self.alpha_bars[s] if s >= 0 else torch.ones_like(at)
        ratio = at / a_s
        beta = 1 - ratio
        variance = beta * (1 - a_s) / (1 - at)
        mean = ((a_s.sqrt() * beta / (1 - at)) * x0_prediction +
                (ratio.sqrt() * (1 - a_s) / (1 - at)) * xt)
        return mean, variance.clamp_min(0)

    @torch.inference_mode()
    def sample(self, model, count=64, steps=1000, method='ancestral', seed=2026,
               device='cpu', initial_noise=None, spacing='uniform', *,
               class_labels=None, guidance_scale=1.0):
        if method not in ('ancestral', 'ddim'):
            raise ValueError('method must be ancestral or ddim')
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError('guidance_scale must be finite and nonnegative')
        if class_labels is None and guidance_scale != 1:
            raise ValueError('guidance_scale requires class_labels')
        if class_labels is not None:
            if class_labels.shape != (count,) or class_labels.dtype not in (torch.int32, torch.int64):
                raise ValueError('class_labels must be an integer tensor of shape [count]')
            class_labels = class_labels.to(device=device)
        model.eval()
        generator = torch.Generator(device=device).manual_seed(seed)
        xt = (torch.randn(count, 1, 28, 28, generator=generator, device=device)
              if initial_noise is None else initial_noise.to(device).clone())
        if xt.shape != (count, 1, 28, 28):
            raise ValueError('initial_noise must have shape [count, 1, 28, 28]')
        times = self.sampling_times(steps, spacing=spacing)
        for i, t in enumerate(times):
            s = times[i + 1] if i + 1 < len(times) else -1
            time = torch.full((count,), t, device=device, dtype=torch.long)
            predicted_noise = predict_noise(model, xt, time, class_labels, guidance_scale)
            at = self.alpha_bars[t]
            x0 = ((xt - (1 - at).sqrt() * predicted_noise) / at.sqrt()).clamp(-1, 1)
            if method == 'ancestral':
                mean, variance = self.posterior(xt, x0, t, s)
                if s >= 0:
                    noise = torch.randn(xt.shape, generator=generator, device=device)
                    xt = mean + variance.sqrt() * noise
                else:
                    xt = mean  # No extra noise at the final step.
            else:
                # Deterministic DDIM (eta=0); recompute epsilon after x0 clipping.
                a_s = self.alpha_bars[s] if s >= 0 else torch.ones_like(at)
                epsilon = (xt - at.sqrt() * x0) / (1 - at).sqrt()
                xt = a_s.sqrt() * x0 + (1 - a_s).sqrt() * epsilon
        return xt.clamp(-1, 1)
