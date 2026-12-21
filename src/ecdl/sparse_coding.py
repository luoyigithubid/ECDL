# Copyright (C) 2015-2021 Brendt Wohlberg
# Modifications Copyright (C) 2026 ECDL Authors
# SPDX-License-Identifier: BSD-3-Clause
r"""ADMM sparse coding for correlation-form equivariant dictionaries.

This module is derived from SPORCO's convolutional BPDN implementation.  The
linear inverse problem is evaluated in *correlation* mode to match the kernel
convention used by ``e2cnn.nn.R2Conv``.  The nonsmooth proximal step respects
the field decomposition: ordinary scalar/permutation representations use
componentwise :math:`\ell_1` shrinkage, while two-dimensional irreducible
vector fields use an :math:`\ell_{2,1}` block shrinkage.
"""

from __future__ import annotations

import copy

import numpy as np
import sporco.cnvrep as cr
import sporco.linalg as sl
import sporco.prox as prox
from numpy.typing import ArrayLike, NDArray
from sporco.admm import admm
from sporco.fft import (
    empty_aligned,
    empty_aligned_func,
    fftn_func,
    fl2norm2_func,
    ifftn_func,
    real_dtype,
)
from sporco.util import u


class CorrelationCBPDNBase(admm.ADMMEqual):
    """SPORCO-compatible CBPDN base using correlation synthesis.

    The class solves the quadratic ADMM ``X`` step in the Fourier domain and
    delegates the regularisation proximal operator to subclasses.  Arrays use
    SPORCO's standard layout:

    ``S: (H, W, C, K, 1)``
        ``K`` signals with ``C`` output-field channels.
    ``D: (h, w, C, 1, M)``
        ``M`` sampled dictionary channels.
    ``X: (H, W, 1, K, M)``
        Sparse coefficient maps.

    The public class :class:`EquivariantConvSparseCoding` supplies the field
    aware regulariser.
    """

    class Options(admm.ADMMEqual.Options):
        """Configuration for the correlation-form ADMM solver."""

        defaults = copy.deepcopy(admm.ADMMEqual.Options.defaults)
        defaults.update(
            {
                "AuxVarObj": False,
                "fEvalX": True,
                "gEvalY": False,
                "ReturnX": False,
                "HighMemSolve": False,
                "LinSolveCheck": False,
                "RelaxParam": 1.8,
                "NonNegCoef": False,
                "NoBndryCross": False,
                "CorrelationMode": True,
            }
        )
        defaults["AutoRho"].update(
            {
                "Enabled": True,
                "Period": 1,
                "AutoScaling": True,
                "Scaling": 1000.0,
                "RsdlRatio": 1.2,
            }
        )

        def __init__(self, options=None):
            super().__init__({} if options is None else options)

        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if key == "AuxVarObj":
                self["fEvalX"] = not bool(value)
                self["gEvalY"] = bool(value)

    itstat_fields_objfn = ("ObjFun", "DFid", "Reg")
    itstat_fields_extra = ("XSlvRelRes",)
    hdrtxt_objfn = ("Fnc", "DFid", "Reg")
    hdrval_objfun = {"Fnc": "ObjFun", "DFid": "DFid", "Reg": "Reg"}

    def __init__(self, dictionary, signal, options=None, dimK=None, dimN=2):
        if dimN != 2:
            raise ValueError("ECDL currently supports two spatial dimensions only.")
        if options is None:
            options = self.Options()

        self.real_dtype = np.isrealobj(dictionary) and np.isrealobj(signal)
        self.empty_aligned = empty_aligned_func(self.real_dtype)
        self.fftn = fftn_func(self.real_dtype)
        self.ifftn = ifftn_func(self.real_dtype)
        self.fl2norm2 = fl2norm2_func(self.real_dtype)

        if not hasattr(self, "cri"):
            self.cri = cr.CSC_ConvRepIndexing(dictionary, signal, dimK=dimK, dimN=dimN)
        super().__init__(self.cri.shpX, np.asarray(signal).dtype, options)

        self.D = np.asarray(
            np.asarray(dictionary).reshape(self.cri.shpD), dtype=self.dtype
        )
        self.S = np.asarray(np.asarray(signal).reshape(self.cri.shpS), dtype=self.dtype)
        self.Sf = self.fftn(self.S, None, self.cri.axisN)
        self.YU = empty_aligned(self.Y.shape, dtype=self.dtype)
        self.Xf = self.empty_aligned(self.Y.shape, self.cri.axisN, self.dtype)

        # The sampled filter is stored with index zero as the correlation
        # origin.  A negative half-support roll maps coefficients to the
        # filter-centred geometric coordinate system used in equivariance
        # measurements and visualisations.
        half_support = int(self.cri.shpD[0] // 2)
        self.phase_shift = -half_support if options["CorrelationMode"] else half_support
        self.roll_shift = self.phase_shift
        self.setdict()

    def setdict(self, dictionary=None):
        """Replace the dictionary and refresh all Fourier-domain caches."""

        if dictionary is not None:
            dictionary_array = np.asarray(dictionary)
            if not np.issubdtype(dictionary_array.dtype, np.floating):
                raise TypeError("The sampled dictionary must be real floating point.")
            if not np.all(np.isfinite(dictionary_array)):
                raise ValueError("The sampled dictionary contains NaN or infinity.")
            self.D = dictionary_array.astype(self.dtype, copy=False).reshape(
                self.cri.shpD
            )
        self.Df = self.fftn(self.D, self.cri.Nv, self.cri.axisN)

        if self.opt["CorrelationMode"]:
            self.DSf = self.Df * self.Sf
        else:
            self.DSf = np.conj(self.Df) * self.Sf
        if self.cri.Cd > 1:
            self.DSf = np.sum(self.DSf, axis=self.cri.axisC, keepdims=True)

        if self.opt["HighMemSolve"] and self.cri.Cd == 1:
            synthesis = np.conj(self.Df) if self.opt["CorrelationMode"] else self.Df
            self.c = sl.solvedbi_sm_c(
                synthesis, np.conj(synthesis), self.rho, self.cri.axisM
            )
        else:
            self.c = None

    def getcoef(self):
        """Return the selected ADMM minimiser in SPORCO layout."""

        return self.getmin()

    def get_centered_coef(self) -> NDArray[np.generic]:
        """Return coefficient maps in filter-centred geometric coordinates."""

        coefficients = self.X if self.opt["ReturnX"] else self.Y
        return np.roll(
            coefficients,
            (self.phase_shift, self.phase_shift),
            axis=self.cri.axisN,
        )

    def restore_internal_phase(self, centered_coefficients: ArrayLike):
        """Undo :meth:`get_centered_coef` before calling ``reconstruct``."""

        return np.roll(
            np.asarray(centered_coefficients),
            (-self.phase_shift, -self.phase_shift),
            axis=self.cri.axisN,
        )

    def xstep(self):
        """Solve the quadratic coefficient subproblem in the Fourier domain."""

        synthesis = np.conj(self.Df) if self.opt["CorrelationMode"] else self.Df
        self.YU[:] = self.Y - self.U
        right_hand_side = self.DSf + self.rho * self.fftn(self.YU, None, self.cri.axisN)
        if self.cri.Cd == 1:
            self.Xf[:] = sl.solvedbi_sm(
                synthesis,
                self.rho,
                right_hand_side,
                self.c,
                self.cri.axisM,
            )
        else:
            self.Xf[:] = sl.solvemdbi_ism(
                synthesis,
                self.rho,
                right_hand_side,
                self.cri.axisM,
                self.cri.axisC,
            )
        self.X = self.ifftn(self.Xf, self.cri.Nv, self.cri.axisN)

        if self.opt["LinSolveCheck"]:
            dictionary_op = lambda value: sl.inner(
                synthesis, value, axis=self.cri.axisM
            )
            if self.cri.Cd == 1:
                adjoint_op = lambda value: np.conj(synthesis) * value
            else:
                adjoint_op = lambda value: sl.inner(
                    np.conj(synthesis), value, axis=self.cri.axisC
                )
            lhs = adjoint_op(dictionary_op(self.Xf)) + self.rho * self.Xf
            self.xrrs = sl.rrs(lhs, right_hand_side)
        else:
            self.xrrs = None

    def ystep(self):
        """Apply optional feasibility restrictions after subclass shrinkage."""

        if self.opt["NonNegCoef"]:
            self.Y[self.Y < 0.0] = 0.0
        if self.opt["NoBndryCross"]:
            for axis in range(self.cri.dimN):
                index = (slice(None),) * axis + (slice(1 - self.D.shape[axis], None),)
                self.Y[index] = 0.0

    def obfn_fvarf(self):
        return (
            self.Xf if self.opt["fEvalX"] else self.fftn(self.Y, None, self.cri.axisN)
        )

    def eval_objfn(self):
        fidelity = self.obfn_dfd()
        regulariser = self.obfn_reg()
        return (fidelity + regulariser[0], fidelity) + regulariser[1:]

    def obfn_dfd(self):
        synthesis = np.conj(self.Df) if self.opt["CorrelationMode"] else self.Df
        residual = sl.inner(synthesis, self.obfn_fvarf(), axis=self.cri.axisM) - self.Sf
        return self.fl2norm2(residual, self.S.shape, axis=self.cri.axisN) / 2.0

    def obfn_reg(self):
        raise NotImplementedError

    def itstat_extra(self):
        return (self.xrrs,)

    def rhochange(self):
        if self.opt["HighMemSolve"] and self.cri.Cd == 1:
            synthesis = np.conj(self.Df) if self.opt["CorrelationMode"] else self.Df
            self.c = sl.solvedbi_sm_c(
                synthesis, np.conj(synthesis), self.rho, self.cri.axisM
            )

    def reconstruct(self, coefficients=None):
        """Synthesize signals from internal-phase coefficient maps."""

        if coefficients is None:
            coefficients = self.Y
        synthesis = np.conj(self.Df) if self.opt["CorrelationMode"] else self.Df
        coefficient_fft = self.fftn(coefficients, None, self.cri.axisN)
        signal_fft = np.sum(synthesis * coefficient_fft, axis=self.cri.axisM)
        return self.ifftn(signal_fft, self.cri.Nv, self.cri.axisN)


class EquivariantConvSparseCoding(CorrelationCBPDNBase):
    r"""Solve the field-aware equivariant convolutional sparse-coding problem.

    For dictionary ``D``, signals ``S``, and coefficient fields ``Z``, this
    class minimises

    .. math::

       \frac{1}{2}\|D \star Z-S\|_2^2 + \lambda\,\Omega(Z),

    where ``star`` denotes circular correlation.  ``Omega`` is componentwise
    :math:`\ell_1` for scalar and permutation-type fields.  A two-dimensional
    irreducible field is shrunk jointly with its Euclidean fibre norm, which
    preserves rotations within that vector fibre.

    Parameters
    ----------
    dictionary, signal:
        Arrays accepted by SPORCO's ``CSC_ConvRepIndexing``.
    code_type:
        E2CNN ``FieldType`` describing the coefficient-channel decomposition.
        Its total size must equal the SPORCO filter/channel count ``M``.
    lmbda:
        Sparse regularisation weight.  If omitted, a conservative data-driven
        value ``0.1 * max(|D^T S|)`` is used.
    """

    class Options(CorrelationCBPDNBase.Options):
        defaults = copy.deepcopy(CorrelationCBPDNBase.Options.defaults)
        defaults.update({"L1Weight": 1.0})

        def __init__(self, options=None):
            super().__init__({} if options is None else options)

    itstat_fields_objfn = ("ObjFun", "DFid", "RegL1")
    hdrtxt_objfn = ("Fnc", "DFid", u("Regℓ1"))
    hdrval_objfun = {"Fnc": "ObjFun", "DFid": "DFid", u("Regℓ1"): "RegL1"}

    def __init__(
        self,
        dictionary,
        signal,
        code_type,
        lmbda=None,
        options=None,
        dimK=None,
        dimN=2,
    ):
        dictionary_array = np.asarray(dictionary)
        signal_array = np.asarray(signal)
        if not np.issubdtype(dictionary_array.dtype, np.floating):
            raise TypeError("The sampled dictionary must be real floating point.")
        if not np.issubdtype(signal_array.dtype, np.floating):
            raise TypeError("Sparse-coding signals must be real floating point.")
        if not np.all(np.isfinite(dictionary_array)):
            raise ValueError("The sampled dictionary contains NaN or infinity.")
        if not np.all(np.isfinite(signal_array)):
            raise ValueError("Sparse-coding signals contain NaN or infinity.")
        if code_type is None:
            raise ValueError("code_type must be an E2CNN FieldType.")
        if options is None:
            options = self.Options()
        self.set_dtype(options, signal_array.dtype)

        # ADMM construction may call the overridden ``uinit`` method. Make an
        # explicitly supplied lambda available before that call; for the
        # data-driven default, ``uinit`` safely falls back to a zero dual
        # variable and lambda is computed once D^T S is available.
        if lmbda is None:
            self.lmbda = None
        else:
            try:
                lmbda = float(lmbda)
            except (TypeError, ValueError) as error:
                raise TypeError("lmbda must be a scalar.") from error
            if not np.isfinite(lmbda) or lmbda < 0.0:
                raise ValueError("lmbda must be a finite non-negative scalar.")
            self.lmbda = real_dtype(self.dtype).type(lmbda)
        super().__init__(dictionary, signal, options, dimK, dimN)

        if int(code_type.size) != int(self.cri.M):
            raise ValueError(
                f"Code FieldType size {code_type.size} does not match the "
                f"dictionary/coefficient channel count M={self.cri.M}."
            )
        self.code_type = code_type
        self._validate_code_regulariser()
        self._has_vector_fibre_blocks = any(
            representation.irreducible and int(representation.size) == 2
            for representation in self.code_type.representations
        )

        if self.lmbda is None:
            self.lmbda = real_dtype(self.dtype).type(
                0.1 * float(np.max(np.abs(self.DSf)))
            )

        self.set_attr(
            "rho",
            options["rho"],
            dval=50.0 * self.lmbda + 1.0,
            dtype=real_dtype(self.dtype),
            reset=True,
        )
        if options["HighMemSolve"] and self.cri.Cd == 1:
            # ``setdict`` ran during base construction, before the
            # lambda-dependent rho above was finalised.
            self.rhochange()
        rho_target = (
            float(1.0 + 18.3 ** (np.log10(self.lmbda) + 1.0))
            if self.lmbda != 0.0
            else 1.0
        )
        self.set_attr(
            "rho_xi",
            options["AutoRho", "RsdlTarget"],
            dval=rho_target,
            dtype=real_dtype(self.dtype),
            reset=True,
        )
        l1_weights = np.asarray(options["L1Weight"], dtype=real_dtype(self.dtype))
        if not np.all(np.isfinite(l1_weights)) or np.any(l1_weights < 0.0):
            raise ValueError("L1Weight must contain finite non-negative values.")
        self.wl1 = l1_weights.reshape(cr.l1Wshape(l1_weights, self.cri))
        self._validate_regularisation_weights()

    @staticmethod
    def _componentwise_l1_is_invariant(representation, tolerance=1e-6):
        """Return whether every finite-group matrix is a signed permutation."""

        elements = getattr(representation.group, "elements", None)
        if elements is None:
            return False
        for element in elements:
            matrix = np.asarray(representation(element), dtype=np.float64)
            absolute = np.abs(matrix)
            binary = np.logical_or(
                np.isclose(absolute, 0.0, atol=tolerance),
                np.isclose(absolute, 1.0, atol=tolerance),
            )
            if not np.all(binary):
                return False
            if not np.allclose(absolute.sum(axis=0), 1.0, atol=tolerance):
                return False
            if not np.allclose(absolute.sum(axis=1), 1.0, atol=tolerance):
                return False
        return True

    def _validate_code_regulariser(self):
        """Reject representation blocks for which the chosen norm is invalid."""

        for representation in self.code_type.representations:
            width = int(representation.size)
            if representation.irreducible and width not in (1, 2):
                raise NotImplementedError(
                    "Only one- and two-dimensional irreducible code fields "
                    "are supported."
                )
            if (
                not representation.irreducible
                and width > 1
                and not self._componentwise_l1_is_invariant(representation)
            ):
                raise ValueError(
                    f"Representation {representation.name!r} does not act by "
                    "signed permutations, so componentwise l1 shrinkage is "
                    "not equivariant. Decompose it into supported irreducible "
                    "fields or choose an invariant group norm."
                )

    def _broadcast_regularisation_weights(self, shape):
        """Broadcast ``L1Weight`` to a coefficient array without copying."""

        try:
            return np.broadcast_to(self.wl1, shape)
        except ValueError as error:
            raise ValueError(
                f"L1Weight with SPORCO shape {self.wl1.shape} cannot be "
                f"broadcast to coefficient shape {tuple(shape)}."
            ) from error

    def _validate_regularisation_weights(self):
        """Require regularisation weights invariant under the field action.

        Spatially or sample-dependent weights do not commute with the declared
        group action unless they are transformed as additional data, which
        this solver does not do. Component weights must also be fixed by the
        absolute representation matrices. For a 2-D irreducible orthogonal
        field, this reduces to requiring the same scalar on both components.
        """

        weights = self._broadcast_regularisation_weights(self.cri.shpX)
        channel_offset = 0
        for representation in self.code_type.representations:
            width = int(representation.size)
            block = weights[..., channel_offset : channel_offset + width]
            flattened = block.reshape(-1, width)
            reference = flattened[0]
            if not np.allclose(flattened, reference[None, :]):
                raise ValueError(
                    "L1Weight must be constant over spatial positions and "
                    "samples in an equivariant sparse-coding problem."
                )
            if representation.irreducible and width == 2:
                if not np.allclose(reference[0], reference[1]):
                    raise ValueError(
                        "L1Weight must be identical on both components of "
                        "every irreducible 2-D code field to preserve "
                        "equivariance."
                    )
            elif not representation.irreducible and width > 1:
                for element in representation.group.elements:
                    absolute = np.abs(
                        np.asarray(representation(element), dtype=np.float64)
                    )
                    if not np.allclose(absolute.T @ reference, reference):
                        raise ValueError(
                            f"L1Weight is not invariant under representation "
                            f"{representation.name!r}. Use one weight per "
                            "component orbit (one scalar for a regular field)."
                        )
            channel_offset += width

    def uinit(self, shape):
        if self.opt["Y0"] is None or self.lmbda is None or not hasattr(self, "rho"):
            return np.zeros(shape, dtype=self.dtype)
        return (self.lmbda / self.rho) * np.sign(self.Y)

    @staticmethod
    def _vector_soft_threshold(values, threshold):
        """Stable block soft thresholding along the last fibre axis."""

        norm = np.linalg.norm(values, ord=2, axis=-1, keepdims=True)
        scale = np.zeros_like(norm)
        np.divide(
            np.maximum(norm - threshold, 0.0),
            norm,
            out=scale,
            where=norm > 0.0,
        )
        return values * scale

    def ystep(self):
        """Apply field-aware shrinkage, then generic coefficient constraints."""

        weights = self._broadcast_regularisation_weights(self.AX.shape)
        values = self.AX + self.U

        # Scalar, regular, and signed-permutation fields all use the same
        # componentwise l1 proximal operator.  Applying it once avoids the
        # per-representation allocation/slicing overhead present in the
        # research prototype and makes frozen-coding timings more comparable
        # with SPORCO's vectorised ConvBPDN implementation.
        if not self._has_vector_fibre_blocks:
            threshold = (self.lmbda / self.rho) * weights
            self.Y = prox.prox_l1(values, threshold)
            super().ystep()
            return

        result = np.empty_like(self.U)
        channel_offset = 0

        for representation in self.code_type.representations:
            width = int(representation.size)
            block = slice(channel_offset, channel_offset + width)
            block_values = values[..., block]
            block_weights = weights[..., block]
            if representation.irreducible and width == 2:
                # The validation above guarantees that either component can
                # supply the scalar fibre weight.
                threshold = (self.lmbda / self.rho) * block_weights[..., :1]
                result[..., block] = self._vector_soft_threshold(
                    block_values, threshold
                )
            else:
                threshold = (self.lmbda / self.rho) * block_weights
                result[..., block] = prox.prox_l1(block_values, threshold)
            channel_offset += width

        if channel_offset != self.cri.M:
            raise RuntimeError(
                "The FieldType representation blocks do not cover all "
                f"{self.cri.M} coefficient channels."
            )
        self.Y = result
        super().ystep()

    def regulariser_value(self, coefficients: ArrayLike) -> float:
        """Evaluate the weighted field-aware sparsity functional ``Omega``."""

        values = np.asarray(coefficients)
        weights = self._broadcast_regularisation_weights(values.shape)
        total = 0.0
        channel_offset = 0
        for representation in self.code_type.representations:
            width = int(representation.size)
            block = slice(channel_offset, channel_offset + width)
            block_values = values[..., block]
            block_weights = weights[..., block]
            if representation.irreducible and width == 2:
                fibre_norm = np.linalg.norm(block_values, ord=2, axis=-1)
                total += float(np.sum(block_weights[..., 0] * fibre_norm))
            else:
                total += float(np.sum(np.abs(block_weights * block_values)))
            channel_offset += width
        return total

    def obfn_reg(self):
        regulariser = self.regulariser_value(self.obfn_gvar())
        if self.lmbda is None:
            raise RuntimeError("Sparse regularisation weight was not initialised.")
        return (self.lmbda * regulariser, regulariser)


# Backward-compatible public name used in the manuscript experiments.
