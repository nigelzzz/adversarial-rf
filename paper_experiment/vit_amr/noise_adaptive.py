"""Noise-adaptive perturbation budget and PGD, Sec. 5.2-5.3 of Li et al., S&P 2025."""

import torch
import torch.nn.functional as F


def noise_energy(x, snr_db):
    """Per-burst noise energy E_n (Eq. 17), shape [B, 1, 1].

    The paper records ambient noise over the air. RML2016.10a has no noise recording, so the
    noise energy comes from the SNR label: E_x = E_s + E_n and E_s / E_n = 10^(SNR/10).
    Only attack crafting uses the label; the classifier never sees it.
    """
    e_x = x.pow(2).sum(dim=(1, 2), keepdim=True)
    return e_x / (1.0 + 10.0 ** (snr_db.to(x).view(-1, 1, 1) / 10.0))


def power_match(p, e_n):
    """Scale p so that its energy equals e_n, Eq. (18)."""
    return p * torch.sqrt(e_n / p.pow(2).sum(dim=(1, 2), keepdim=True).clamp_min(1e-30))


def noise_adaptive_eps(x, snr_db):
    """epsilon = ||p||_inf of the power-matched perturbation, Eq. (19), shape [B, 1, 1].

    An L_inf attack drives p to +-1 patterns, for which the result is sqrt(E_n / (2L)).
    """
    p = power_match(torch.ones_like(x), noise_energy(x, snr_db))
    return p.abs().amax(dim=(1, 2), keepdim=True)


def minmax_eps(x, eps=0.03):
    """The repo's fixed budget: eps times the per-burst value range."""
    return eps * (x.amax(dim=(1, 2), keepdim=True) - x.amin(dim=(1, 2), keepdim=True))


def pgd(model, x, y, eps, steps, alpha, amp=False):
    """L_inf PGD (Eq. 14) with random start and per-burst eps [B, 1, 1].

    alpha is relative to eps: the paper's 0.125 for 20 steps is the usual 2.5 / steps, so
    its 0.36 (10 steps, training) is read the same way.
    """
    delta = (torch.rand_like(x) * 2 - 1) * eps
    for _ in range(steps):
        delta.requires_grad_(True)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
            loss = F.cross_entropy(model(x + delta)[0].float(), y, reduction='sum')
        grad, = torch.autograd.grad(loss, delta)
        delta = delta.detach() + alpha * eps * grad.sign()
        delta = torch.minimum(torch.maximum(delta, -eps), eps)
    return (x + delta).detach()


def _dlr_targeted(logits, y, target):
    """Targeted difference-of-logits-ratio loss (Croce & Hein, ICML 2020)."""
    s = logits.sort(dim=1).values
    z_y = logits.gather(1, y[:, None])[:, 0]
    z_t = logits.gather(1, target[:, None])[:, 0]
    return -(z_y - z_t) / (s[:, -1] - 0.5 * (s[:, -3] + s[:, -4]) + 1e-12)


def apgd(model, x, y, eps, steps, target=None):
    """Auto-PGD (Croce & Hein, ICML 2020) with per-burst L_inf eps [B, 1, 1].

    Cross-entropy loss, or targeted DLR when `target` is given. Returns a misclassified
    point where one was found, otherwise the clean x. torchattacks' APGD cannot be used here
    because it needs one eps for the whole batch.
    """
    def evaluate(z):
        z = z.detach().requires_grad_(True)
        logits = model(z)[0]
        loss = (F.cross_entropy(logits, y, reduction='none') if target is None
                else _dlr_targeted(logits, y, target))
        grad, = torch.autograd.grad(loss.sum(), z)
        return loss.detach(), grad, logits.argmax(1) != y

    def project(z):
        return torch.minimum(torch.maximum(z, x - eps), x + eps)

    checks, p0, p1 = [0], 0.0, 0.22
    while p1 < 1:
        checks.append(int(-(-p1 * steps // 1)))
        p0, p1 = p1, p1 + max(p1 - p0 - 0.03, 0.06)

    z = project(x + (torch.rand_like(x) * 2 - 1) * eps)
    loss, grad, fooled = evaluate(z)
    adv = torch.where(fooled[:, None, None], z, x)
    z_best, grad_best, loss_best = z.clone(), grad.clone(), loss.clone()
    step = 2.0 * eps
    z_prev, loss_prev = z, loss
    gains = torch.zeros_like(loss)
    loss_check, halved_last, last = loss_best.clone(), torch.zeros_like(fooled), 0
    for k in range(steps):
        a = 1.0 if k == 0 else 0.75
        z_step = project(z + step * grad.sign())
        z_new = project(z + a * (z_step - z) + (1 - a) * (z - z_prev))
        z_prev, z = z, z_new
        loss, grad, fooled = evaluate(z)
        adv = torch.where(fooled[:, None, None], z, adv)
        gains += (loss > loss_prev).float()
        loss_prev = loss
        up = loss > loss_best
        loss_best = torch.where(up, loss, loss_best)
        z_best = torch.where(up[:, None, None], z, z_best)
        grad_best = torch.where(up[:, None, None], grad, grad_best)
        if k + 1 in checks:
            halve = (gains < 0.75 * (k + 1 - last)) | (~halved_last & (loss_best <= loss_check))
            m = halve[:, None, None]
            step = torch.where(m, step / 2, step)
            z, grad = torch.where(m, z_best, z), torch.where(m, grad_best, grad)
            loss_prev = torch.where(halve, loss_best, loss_prev)
            loss_check, halved_last, last = loss_best.clone(), halve, k + 1
            gains.zero_()
    return adv.detach()


def apgd_worst_case(model, x, y, eps, ce_steps=50, t_steps=20, n_targets=9):
    """APGD-CE, then targeted APGD on each of the 9 runner-up classes, on what survives."""
    x_out = x.clone()
    with torch.no_grad():
        logits = model(x)[0]
        order = logits.scatter(1, y[:, None], -float('inf')).argsort(1, descending=True)
        alive = logits.argmax(1) == y
    for t in range(-1, n_targets):
        if not alive.any():
            break
        i = alive.nonzero()[:, 0]
        target = None if t < 0 else order[i, t]
        x_out[i] = apgd(model, x[i], y[i], eps[i], ce_steps if t < 0 else t_steps, target)
        with torch.no_grad():
            alive = model(x_out)[0].argmax(1) == y
    return x_out
