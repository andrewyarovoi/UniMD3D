import torch
from torch.autograd import Function

import pointops2_cuda as pointops_cuda

class FurthestSampling(Function):
    @staticmethod
    def forward(ctx, xyz, offset, new_offset):
        """
        input: xyz: (n, 3), offset: (b), new_offset: (b)
        output: idx: (m)
        """
        # ensure contiguous & device
        if not xyz.is_contiguous():
            xyz = xyz.contiguous()
        device = xyz.device
        n = xyz.shape[0]
        b = offset.shape[0]

        # compute per-batch sizes and maximum
        # offset contains cumulative counts: first element == size of first batch
        if offset.numel() > 1:
            sizes = offset.clone()
            sizes[1:] = offset[1:] - offset[:-1]
        else:
            sizes = offset.clone()
        n_max = int(sizes.max().item())

        m = int(new_offset[b - 1].item())
        # tmp: large initial distances
        tmp = torch.full((n,), 1e10, dtype=torch.float32, device=device)
        idx = torch.zeros((m,), dtype=torch.int32, device=device)
        pointops_cuda.furthestsampling_cuda(b, n_max, xyz, offset, new_offset, tmp, idx)
        # tmp freed when out of scope
        return idx


furthestsampling = FurthestSampling.apply


class KNNQuery(Function):
    @staticmethod
    def forward(ctx, nsample, xyz, new_xyz, offset, new_offset):
        """
        input: xyz: (n, 3), new_xyz: (m, 3), offset: (b), new_offset: (b)
        output: idx: (m, nsample), dist: (m, nsample)  (returns sqrt of dist2)
        """
        if new_xyz is None:
            new_xyz = xyz

        if not xyz.is_contiguous():
            xyz = xyz.contiguous()
        if not new_xyz.is_contiguous():
            new_xyz = new_xyz.contiguous()

        device = xyz.device
        m = new_xyz.shape[0]

        idx = torch.zeros((m, nsample), dtype=torch.int32, device=device)
        dist2 = torch.zeros((m, nsample), dtype=torch.float32, device=device)
        pointops_cuda.knnquery_cuda(m, nsample, xyz, new_xyz, offset, new_offset, idx, dist2)
        return idx, torch.sqrt(dist2)


knnquery = KNNQuery.apply


class Grouping(Function):
    @staticmethod
    def forward(ctx, input, idx):
        """
        input: input: (n, c), idx : (m, nsample)
        output: (m, nsample, c)
        """
        if not input.is_contiguous():
            input = input.contiguous()
        if not idx.is_contiguous():
            idx = idx.contiguous()

        m, nsample = idx.shape[0], idx.shape[1]
        n, c = input.shape[0], input.shape[1]
        output = torch.empty((m, nsample, c), dtype=input.dtype, device=input.device)
        pointops_cuda.grouping_forward_cuda(m, nsample, c, input, idx, output)
        ctx.n = n
        ctx.save_for_backward(idx)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """
        input: grad_out: (m, nsample, c)
        output: (n, c), None
        """
        n = ctx.n
        (idx,) = ctx.saved_tensors
        m, nsample, c = grad_output.shape
        grad_input = torch.zeros((n, c), dtype=grad_output.dtype, device=grad_output.device)
        pointops_cuda.grouping_backward_cuda(m, nsample, c, grad_output, idx, grad_input)
        return grad_input, None


grouping = Grouping.apply


def queryandgroup(nsample, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz=True):
    """
    input: xyz: (n, 3), new_xyz: (m, 3), feat: (n, c), idx: (m, nsample), offset: (b), new_offset: (b)
    output: new_feat: (m, nsample, 3+c) or (m, nsample, c) depending on use_xyz
    """
    if new_xyz is None:
        new_xyz = xyz

    if not xyz.is_contiguous():
        xyz = xyz.contiguous()
    if not new_xyz.is_contiguous():
        new_xyz = new_xyz.contiguous()
    if not feat.is_contiguous():
        feat = feat.contiguous()

    if idx is None:
        idx, _ = knnquery(nsample, xyz, new_xyz, offset, new_offset)  # (m, nsample)

    m = new_xyz.shape[0]
    c = feat.shape[1]

    # use long indices for PyTorch indexing
    flat_idx = idx.view(-1).long()
    grouped_xyz = xyz[flat_idx, :].view(m, nsample, 3)
    grouped_xyz = grouped_xyz - new_xyz.unsqueeze(1)  # (m, nsample, 3)

    grouped_feat = feat[flat_idx, :].view(m, nsample, c)

    if use_xyz:
        return torch.cat((grouped_xyz, grouped_feat), dim=-1)
    else:
        return grouped_feat


class Subtraction(Function):
    @staticmethod
    def forward(ctx, input1, input2, idx):
        """
        input: input1: (n, c), input2: (n, c), idx: (n, nsample)
        output:  (n, nsample, c)
        """
        if not input1.is_contiguous():
            input1 = input1.contiguous()
        if not input2.is_contiguous():
            input2 = input2.contiguous()
        if not idx.is_contiguous():
            idx = idx.contiguous()

        n, c = input1.shape
        nsample = idx.shape[-1]
        output = torch.zeros((n, nsample, c), dtype=input1.dtype, device=input1.device)
        pointops_cuda.subtraction_forward_cuda(n, nsample, c, input1, input2, idx, output)
        ctx.save_for_backward(idx)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """
        input: grad_out: (n, nsample, c)
        output: grad_input1: (n, c), grad_input2: (n, c)
        """
        (idx,) = ctx.saved_tensors
        n, nsample, c = grad_output.shape
        grad_input1 = torch.zeros((n, c), dtype=grad_output.dtype, device=grad_output.device)
        grad_input2 = torch.zeros((n, c), dtype=grad_output.dtype, device=grad_output.device)
        pointops_cuda.subtraction_backward_cuda(n, nsample, c, idx, grad_output, grad_input1, grad_input2)
        return grad_input1, grad_input2, None


subtraction = Subtraction.apply


class Aggregation(Function):
    @staticmethod
    def forward(ctx, input, position, weight, idx):
        """
        input: input: (n, c), position: (n, nsample, c), weight : (n, nsample, c'), idx: (n, nsample)
        output: (n, c)
        """
        if not input.is_contiguous():
            input = input.contiguous()
        if not position.is_contiguous():
            position = position.contiguous()
        if not weight.is_contiguous():
            weight = weight.contiguous()
        if not idx.is_contiguous():
            idx = idx.contiguous()

        n, nsample, c = position.shape
        w_c = weight.shape[-1]
        output = torch.zeros((n, c), dtype=input.dtype, device=input.device)
        pointops_cuda.aggregation_forward_cuda(n, nsample, c, w_c, input, position, weight, idx, output)
        ctx.save_for_backward(input, position, weight, idx)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """
        input: grad_out: (n, c)
        output: grad_input: (n, c), grad_position: (n, nsample, c), grad_weight : (n, nsample, c')
        """
        input, position, weight, idx = ctx.saved_tensors
        n, nsample, c = position.shape
        w_c = weight.shape[-1]
        grad_input = torch.zeros((n, c), dtype=grad_output.dtype, device=grad_output.device)
        grad_position = torch.zeros((n, nsample, c), dtype=position.dtype, device=position.device)
        grad_weight = torch.zeros((n, nsample, w_c), dtype=weight.dtype, device=weight.device)
        pointops_cuda.aggregation_backward_cuda(
            n,
            nsample,
            c,
            w_c,
            input,
            position,
            weight,
            idx,
            grad_output,
            grad_input,
            grad_position,
            grad_weight,
        )
        return grad_input, grad_position, grad_weight, None


aggregation = Aggregation.apply


def interpolation(xyz, new_xyz, feat, offset, new_offset, k=3):
    """
    input: xyz: (m, 3), new_xyz: (n, 3), feat: (m, c), offset: (b), new_offset: (b)
    output: (n, c)
    """
    if not xyz.is_contiguous():
        xyz = xyz.contiguous()
    if not new_xyz.is_contiguous():
        new_xyz = new_xyz.contiguous()
    if not feat.is_contiguous():
        feat = feat.contiguous()

    idx, dist = knnquery(k, xyz, new_xyz, offset, new_offset)  # (n, k), (n, k)
    dist_recip = 1.0 / (dist + 1e-8)  # (n, k)
    norm = torch.sum(dist_recip, dim=1, keepdim=True)
    weight = dist_recip / norm  # (n, k)

    device = feat.device
    n = new_xyz.shape[0]
    c = feat.shape[1]
    new_feat = torch.zeros((n, c), dtype=feat.dtype, device=device)
    for i in range(k):
        new_feat += feat[idx[:, i].long(), :] * weight[:, i].unsqueeze(-1)
    return new_feat


class Interpolation(Function):
    @staticmethod
    def forward(ctx, xyz, new_xyz, input, offset, new_offset, k=3):
        """
        input: xyz: (m, 3), new_xyz: (n, 3), input: (m, c), offset: (b), new_offset: (b)
        output: (n, c)
        """
        if not xyz.is_contiguous():
            xyz = xyz.contiguous()
        if not new_xyz.is_contiguous():
            new_xyz = new_xyz.contiguous()
        if not input.is_contiguous():
            input = input.contiguous()

        idx, dist = knnquery(k, xyz, new_xyz, offset, new_offset)  # (n, k), (n, k)
        dist_recip = 1.0 / (dist + 1e-8)  # (n, k)
        norm = torch.sum(dist_recip, dim=1, keepdim=True)
        weight = dist_recip / norm  # (n, k)

        n = new_xyz.shape[0]
        c = input.shape[1]
        output = torch.zeros((n, c), dtype=input.dtype, device=input.device)
        pointops_cuda.interpolation_forward_cuda(n, c, k, input, idx, weight, output)
        ctx.m, ctx.k = input.shape[0], k
        ctx.save_for_backward(idx, weight)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """
        returns grad for input; other grads are None
        """
        m, k = ctx.m, ctx.k
        idx, weight = ctx.saved_tensors
        n, c = grad_output.shape
        grad_input = torch.zeros((m, c), dtype=grad_output.dtype, device=grad_output.device)
        pointops_cuda.interpolation_backward_cuda(n, c, k, grad_output, idx, weight, grad_input)
        return None, None, grad_input, None, None, None


interpolation2 = Interpolation.apply
