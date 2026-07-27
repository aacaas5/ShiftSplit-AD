import torch


class ShiftSplit:
    def __init__(
        self,
        lambda_low_rank=10.0,
        lambda_sparse=8.0,
        num_iterations=20,
        device=None,
    ):

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        self.lambda_low_rank = lambda_low_rank
        self.lambda_sparse = lambda_sparse
        self.num_iterations = num_iterations

    def low_rank_shrink(self, matrix):

        U, singular_values, Vh = torch.linalg.svd(
            matrix,
            full_matrices=False
        )

        shrunk_values = torch.clamp(
            singular_values
            - self.lambda_low_rank,
            min=0.0
        )

        low_rank = (
            U
            @ torch.diag(shrunk_values)
            @ Vh
        )

        return low_rank


    # -----------------------------------------------------
    # Row-wise sparse shrinkage
    # -----------------------------------------------------

    def row_sparse_shrink(self, matrix):

        row_norms = torch.linalg.vector_norm(
            matrix,
            ord=2,
            dim=1,
            keepdim=True
        )

        scale = torch.clamp(
            1.0
            - self.lambda_sparse
            / (row_norms + 1e-8),
            min=0.0
        )

        sparse = scale * matrix

        return sparse


    # -----------------------------------------------------
    # Main decomposition
    # -----------------------------------------------------

    def decompose(self, residual_matrix):

        R = residual_matrix.to(
            self.device
        ).float()

        L = torch.zeros_like(R)
        S = torch.zeros_like(R)


        for _ in range(
            self.num_iterations
        ):

            # Estimate broad/shared component
            L = self.low_rank_shrink(
                R - S
            )

            # Estimate local/sparse component
            S = self.row_sparse_shrink(
                R - L
            )


        reconstruction = L + S

        error = torch.linalg.norm(
            R - reconstruction
        )

        original_norm = torch.linalg.norm(
            R
        )

        relative_error = (
            error
            /
            (original_norm + 1e-8)
        )


        return {
            "R": R.detach().cpu(),
            "L": L.detach().cpu(),
            "S": S.detach().cpu(),
            "relative_error": (
                relative_error.item()
            ),
        }
