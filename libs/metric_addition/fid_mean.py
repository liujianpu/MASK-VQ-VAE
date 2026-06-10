from scipy import linalg
import numpy as np
import torch
from torch import nn


class fid_mean(nn.Module):
    def __init__(self):
        super().__init__()
        pass

    def forward(self, args):
        # Set non-shuffle train loader + extract class-wise images
        if args.model_name == "tunit":
            fid_classwise = []
            # for i in range(len(args.att_to_use)):
            pred_real_ = args.pred_real_list[0]
            pred_fake_ = args.pred_fake_list[0]

            mu_real = np.mean(pred_real_, axis=0)
            std_real = np.cov(pred_real_, rowvar=False)

            mu_fake = np.mean(pred_fake_, axis=0)
            std_fake = np.cov(pred_fake_, rowvar=False)

            fid = self.calculate_frechet_distance_torch(
                mu_fake, std_fake, mu_real, std_real
            )  #####################
            # fid_numpy = calculate_frechet_distance_numpy(mu_fake, std_fake, mu_real, std_real)#####################

            fid_classwise.append(fid)
            return sum(fid_classwise) / len(fid_classwise)
        else:
            return [0]

    def __call__(self, args):
        fid_classwise = self.forward(args)
        return fid_classwise

    def calculate_frechet_distance_numpy(self, mu1, sigma1, mu2, sigma2, eps=1e-6):
        """
        The Frechet Inception Distance between two multivariate Gaussians X_predicted ~ N(mu_1, sigm_1)
        and X_target ~ N(mu_2, sigm_2) is
            d^2 = ||mu_1 - mu_2||^2 + Tr(sigm_1 + sigm_2 - 2*sqrt(sigm_1*sigm_2)).

        Args:
            mu1: mean of activations calculated on predicted samples; numpy.ndarray with shape (dim, ), where 'dim' presents the dimension of Final average pooling features of InceptionV3
            sigma1: covariance matrix over activations calculated on predicted samples; numpy.ndarray with shape (dim, dim),  where 'dim' presents the dimension of Final average pooling features of InceptionV3
            mu2: mean of activations calculated on target samples; numpy.ndarray with shape (dim, ), where 'dim' presents the dimension of Final average pooling features of InceptionV3
            sigma2: covariance matrix over activations calculated on target samples; numpy.ndarray with shape (dim, dim),  where 'dim' presents the dimension of Final average pooling features of InceptionV3
            eps: offset constant. used if sigma_1 @ sigma_2 matrix is singular

        Returns:
            Scalar value of the distance between sets.
        """

        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)

        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)

        assert mu1.shape == mu2.shape
        assert sigma1.shape == sigma2.shape

        diff = mu1 - mu2

        # Product might be almost singular
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        if not np.isfinite(covmean).all():
            msg = (
                "fid calculation produces singular product; "
                "adding %s to diagonal of cov estimates"
            ) % eps
            print(msg)
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

        # Numerical error might give slight imaginary component
        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                m = np.max(np.abs(covmean.imag))
                raise ValueError("Imaginary component {}".format(m))
            covmean = covmean.real

        tr_covmean = np.trace(covmean)

        return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean

    def calculate_frechet_distance_torch(self, mu1, sigma1, mu2, sigma2, eps=1e-6):
        """
        The Frechet Inception Distance between two multivariate Gaussians X_predicted ~ N(mu_1, sigm_1)
        and X_target ~ N(mu_2, sigm_2) is
            d^2 = ||mu_1 - mu_2||^2 + Tr(sigm_1 + sigm_2 - 2*sqrt(sigm_1*sigm_2)).

        Args:
            mu1: mean of activations calculated on predicted samples; numpy.ndarray with shape (dim, ), where 'dim' presents the dimension of Final average pooling features of InceptionV3
            sigma1: covariance matrix over activations calculated on predicted samples; numpy.ndarray with shape (dim, dim),  where 'dim' presents the dimension of Final average pooling features of InceptionV3
            mu2: mean of activations calculated on target samples; numpy.ndarray with shape (dim, ), where 'dim' presents the dimension of Final average pooling features of InceptionV3
            sigma2: covariance matrix over activations calculated on target samples; numpy.ndarray with shape (dim, dim),  where 'dim' presents the dimension of Final average pooling features of InceptionV3
            eps: offset constant. used if sigma_1 @ sigma_2 matrix is singular

        Returns:
            Scalar value of the distance between sets.
        """

        mu1 = torch.from_numpy(mu1)
        sigma1 = torch.from_numpy(sigma1)
        mu2 = torch.from_numpy(mu2)
        sigma2 = torch.from_numpy(sigma2)

        diff = mu1 - mu2
        covmean, _ = self._sqrtm_newton_schulz(sigma1.mm(sigma2))

        # Product might be almost singular
        if not torch.isfinite(covmean).all():
            print(
                f"FID calculation produces singular product; adding {eps} to diagonal of cov estimates"
            )
            offset = torch.eye(sigma1.size(0), device=mu1.device, dtype=mu1.dtype) * eps
            covmean, _ = self._sqrtm_newton_schulz(
                (sigma1 + offset).mm(sigma2 + offset)
            )

        tr_covmean = torch.trace(covmean)
        return (
            diff.dot(diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2 * tr_covmean
        )

    def _sqrtm_newton_schulz(self, matrix: torch.Tensor, num_iters: int = 100):
        """
        Square root of matrix using Newton-Schulz Iterative method
        Source: https://github.com/msubhransu/matrix-sqrt/blob/master/matrix_sqrt.py
        Args:
            matrix: matrix or batch of matrices; tensor with shape (dim, dim)
            num_iters: Number of iteration of the method
        Returns:
            Square root of matrix
            Error
        """

        expected_num_dims = 2
        if matrix.dim() != expected_num_dims:
            raise ValueError(
                f"Input dimension equals {matrix.dim()}, expected {expected_num_dims}"
            )

        if num_iters <= 0:
            raise ValueError(
                f"Number of iteration equals {num_iters}, expected greater than 0"
            )

        dim = matrix.size(0)
        norm_of_matrix = matrix.norm(p="fro")
        Y = matrix.div(norm_of_matrix)
        I = torch.eye(dim, dim, device=matrix.device, dtype=matrix.dtype)
        Z = torch.eye(dim, dim, device=matrix.device, dtype=matrix.dtype)

        s_matrix = torch.empty_like(matrix)
        error = torch.empty(1, device=matrix.device, dtype=matrix.dtype)

        for _ in range(num_iters):
            T = 0.5 * (3.0 * I - Z.mm(Y))
            Y = Y.mm(T)
            Z = T.mm(Z)

            s_matrix = Y * torch.sqrt(norm_of_matrix)
            error = self._approximation_error(matrix, s_matrix)
            if torch.isclose(
                error,
                torch.tensor([0.0], device=error.device, dtype=error.dtype),
                atol=1e-5,
            ):
                break

        return s_matrix, error

    def _approximation_error(self, matrix, s_matrix):
        norm_of_matrix = torch.norm(matrix)
        error = matrix - torch.mm(s_matrix, s_matrix)
        error = torch.norm(error) / norm_of_matrix
        return error
