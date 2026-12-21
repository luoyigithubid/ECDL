# Copyright (C) 2015-2020 Brendt Wohlberg
# Modifications Copyright (C) 2026 ECDL Authors
# SPDX-License-Identifier: BSD-3-Clause
"""Alternating equivariant convolutional dictionary learning."""

from __future__ import annotations

import copy
import logging
from typing import Optional

import numpy as np
import torch
import sporco.cnvrep as cr
import sporco.dictlrn.common as dictlearn_common
from numpy.typing import ArrayLike
from sporco.common import _fix_dynamic_class_lookup
from sporco.dictlrn import dictlrn
from sporco.fft import irfftn, rfftn, rfl2norm2
from sporco.linalg import inner

from ._e2cnn import build_r2conv
from .constraints import (
    build_atom_constraints,
    coefficient_block_ranges,
    complete_atom_norms,
    initialise_atoms_on_boundary,
    project_complete_atoms,
)
from .dictionary_update import EquivariantConvMOD
from .full_basis import build_full_basis
from .sparse_coding import EquivariantConvSparseCoding

LOGGER = logging.getLogger(__name__)


def _default_radial_profile(kernel_size: int) -> tuple[list[float], list[float]]:
    """Return the fixed radial sampling profile used in the paper code.

    The radial amplitudes are intentionally fixed in the current method; only
    expansion coefficients are learned.  Keeping this helper explicit makes
    that modelling limitation visible and provides a single extension point
    for future learnable radial profiles.
    """

    radius = (kernel_size - 1) // 2
    rings = [float(value) for value in range(radius + 1)]
    sigma = [0.6] * len(rings)
    sigma[0] = 0.005
    sigma[-1] = 0.4
    return rings, sigma


class EquivariantConvDictionaryLearning(dictlrn.DictLearn):
    r"""Learn an E2CNN-constrained convolution dictionary and sparse codes.

    Alternating optimisation interleaves one or more ADMM steps of
    :class:`~ecdl.sparse_coding.EquivariantConvSparseCoding` with one or more
    steps of :class:`~ecdl.dictionary_update.EquivariantConvMOD`.  The sampled
    dictionary always lies in the E2CNN equivariant-kernel space.  For each
    complete code-field atom ``j`` it also satisfies

    .. math::

       \frac{1}{c_j}\sum_i\|D_{ij}\|_F^2 \leq 1.

    Parameters
    ----------
    signal:
        Training signals in a layout accepted by SPORCO.  For scalar images
        with one sample axis, use ``(H, W, K)`` and ``dimK=1``.  Vector or
        multi-field signals must keep all field components on the channel
        axis, e.g. ``(H, W, C, K)``.
    initial_weights:
        Optional E2CNN basis-expansion coefficient vector.  Nonzero complete
        atoms are radially initialised on the norm-ball boundary.
    lmbda:
        Sparse regularisation weight.
    options:
        :class:`Options` instance.  ``EquivarianceSetting`` must contain
        signal and code ``FieldType`` objects.
    dimK, dimN:
        SPORCO sample-axis count and spatial dimension count.  ECDL currently
        requires ``dimN=2``.
    """

    class Options(dictlrn.DictLearn.Options):
        """Nested options for alternating ECDL optimisation."""

        defaults = copy.deepcopy(dictlrn.DictLearn.Options.defaults)
        defaults.update(
            {
                "DictSize": None,
                "AccurateDFid": True,
                "EquivarianceSetting": {
                    "signal_fieldtype": None,
                    "feature_fieldtype": None,
                    "kernel_size": 5,
                    "basis_mode": "compact",
                    "rings": None,
                    "sigma": None,
                    "frequencies_cutoff": 3.0,
                },
            }
        )

        # SPORCO's ConstrainedDict reads allowed keys from the *class-level*
        # defaults tree. Build a private deep-copied tree for this subclass so
        # ECSC/wCMOD are valid nested keys without mutating SPORCO's defaults.
        _sparse_defaults = copy.deepcopy(EquivariantConvSparseCoding.Options.defaults)
        _sparse_defaults["MaxMainIter"] = 1
        _sparse_defaults["AutoRho"].update(
            {
                "Period": 10,
                "AutoScaling": False,
                "RsdlRatio": 10.0,
                "Scaling": 2.0,
                "RsdlTarget": 1.0,
            }
        )
        _dictionary_defaults = copy.deepcopy(EquivariantConvMOD.Options.defaults)
        _dictionary_defaults["MaxMainIter"] = 1
        _dictionary_defaults["AutoRho"].update(
            {
                "Period": 10,
                "AutoScaling": False,
                "RsdlRatio": 10.0,
                "Scaling": 2.0,
                "RsdlTarget": 1.0,
            }
        )
        defaults.update({"ECSC": _sparse_defaults, "wCMOD": _dictionary_defaults})
        del _sparse_defaults, _dictionary_defaults

        def __init__(self, options=None, xmethod=None, dmethod=None):
            self.xmethod = "admm" if xmethod is None else str(xmethod)
            self.dmethod = "QR" if dmethod is None else str(dmethod)
            if self.xmethod != "admm":
                raise ValueError("Only the ADMM sparse-coding method is supported.")
            if self.dmethod != "QR":
                raise ValueError("Only the coefficient-space QR update is supported.")
            _fix_dynamic_class_lookup(EquivariantConvSparseCoding.Options, self.xmethod)
            _fix_dynamic_class_lookup(EquivariantConvMOD.Options, self.dmethod)
            super().__init__(
                {
                    "ECSC": EquivariantConvSparseCoding.Options(
                        copy.deepcopy(type(self).defaults["ECSC"])
                    ),
                    "wCMOD": EquivariantConvMOD.Options(
                        copy.deepcopy(type(self).defaults["wCMOD"])
                    ),
                }
            )
            if options is not None:
                self.update(options)

    def __init__(
        self,
        signal: ArrayLike,
        initial_weights: Optional[ArrayLike] = None,
        lmbda: Optional[float] = None,
        options=None,
        xmethod=None,
        dmethod=None,
        dimK=1,
        dimN=2,
    ):
        if dimN != 2:
            raise ValueError("ECDL currently supports two spatial dimensions only.")
        signal_array = np.asarray(signal)
        if not np.issubdtype(signal_array.dtype, np.floating):
            raise TypeError("ECDL training signals must be real floating-point arrays.")
        if not np.all(np.isfinite(signal_array)):
            raise ValueError("ECDL training signals contain NaN or infinity.")

        if options is None:
            options = self.Options(xmethod=xmethod, dmethod=dmethod)
        if xmethod is None:
            xmethod = options.xmethod
        if dmethod is None:
            dmethod = options.dmethod
        if options.xmethod != xmethod or options.dmethod != dmethod:
            raise ValueError(
                "xmethod/dmethod must match those used to construct Options."
            )
        self.opt = options
        self.xmethod = xmethod
        self.dmethod = dmethod
        if not options["ECSC", "CorrelationMode"]:
            raise ValueError("ECDL requires ECSC CorrelationMode=True.")
        if not options["wCMOD", "CorrelationMode"]:
            raise ValueError("ECDL requires wCMOD CorrelationMode=True.")
     

        setting = options["EquivarianceSetting"]
        self.code_type = setting["feature_fieldtype"]
        self.signal_type = setting["signal_fieldtype"]
        if self.code_type is None or self.signal_type is None:
            raise ValueError(
                "EquivarianceSetting must define feature_fieldtype and "
                "signal_fieldtype."
            )
        self.kernel_size = int(setting["kernel_size"])
        if self.kernel_size < 3 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be an odd integer >= 3.")

        rings = setting["rings"]
        sigma = setting["sigma"]
        if rings is None and sigma is None:
            rings, sigma = _default_radial_profile(self.kernel_size)
        elif rings is None or sigma is None:
            raise ValueError("rings and sigma must be provided together.")
        else:
            rings = [float(value) for value in rings]
            sigma = [float(value) for value in sigma]
        if len(rings) != len(sigma) or not rings:
            raise ValueError("rings and sigma must be nonempty and equally sized.")
        if (
            not np.all(np.isfinite(rings))
            or not np.all(np.isfinite(sigma))
            or np.any(np.asarray(rings) < 0.0)
            or np.any(np.asarray(sigma) <= 0.0)
        ):
            raise ValueError("rings must be finite and non-negative; sigma positive.")

        if setting["basis_mode"] == "full":
            self.equivariant_conv = build_full_basis(
                self.code_type, self.signal_type, self.kernel_size,
                initialize=initial_weights is None,
            )
        elif setting["basis_mode"] == "compact":
            self.equivariant_conv = build_r2conv(
                self.code_type, self.signal_type, self.kernel_size, rings=rings,
                sigma=sigma, frequencies_cutoff=setting["frequencies_cutoff"],
                bias=False,
            )
        else:
            raise ValueError("basis_mode must be compact or full.")
        self.basis_expansion = self.equivariant_conv.basisexpansion
        self.basis_dimension = int(self.basis_expansion.dimension())
        LOGGER.info(
            "Constructed an equivariant basis with %d coefficients.",
            self.basis_dimension,
        )

        self.block_ranges = coefficient_block_ranges(
            self.code_type, self.signal_type, self.basis_expansion
        )
        self.atom_constraints = build_atom_constraints(
            self.equivariant_conv, self.block_ranges
        )

        if initial_weights is None:
            initial_weights = self.equivariant_conv.weights.detach().cpu().numpy()
        initial_weights = np.asarray(initial_weights)
        if initial_weights.size != self.basis_dimension:
            raise ValueError(
                f"Expected {self.basis_dimension} initial weights, got "
                f"{initial_weights.size}."
            )
        initial_weights = initialise_atoms_on_boundary(
            initial_weights, self.atom_constraints
        )
        self.initial_weights = project_complete_atoms(
            initial_weights,
            self.atom_constraints,
            tolerance=options["wCMOD"]["AtomProjectionTol"],
            max_iterations=options["wCMOD"]["AtomProjectionMaxIter"],
        ).reshape(-1, 1)

        torch_dtype = self.equivariant_conv.weights.dtype
        sampled = self.basis_expansion(
            torch.as_tensor(self.initial_weights.reshape(-1), dtype=torch_dtype)
        )
        output_channels, input_channels, _ = sampled.shape
        dictionary_size = options["DictSize"]
        if dictionary_size is None:
            dictionary_size = (
                self.kernel_size,
                self.kernel_size,
                output_channels,
                input_channels,
            )
        else:
            expected_size = (
                self.kernel_size,
                self.kernel_size,
                int(output_channels),
                int(input_channels),
            )
            try:
                supplied_size = tuple(int(value) for value in dictionary_size)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "DictSize must be a four-integer tuple matching the "
                    "sampled equivariant kernel."
                ) from error
            if supplied_size != expected_size:
                raise ValueError(
                    "DictSize is determined by the E2CNN kernel and field "
                    f"types: expected {expected_size}, got {supplied_size}."
                )
            dictionary_size = supplied_size

        self.cri = cr.CDU_ConvRepIndexing(dictionary_size, signal_array, dimK, dimN)
        self._validate_layout()
        initial_dictionary = (
            sampled.detach()
            .cpu()
            .permute(2, 0, 1)
            .reshape(
                self.kernel_size,
                self.kernel_size,
                self.cri.Cd,
                self.cri.M,
            )
            .numpy()
        )

        options["wCMOD"].update({"Y0": self.initial_weights})
        sparse_step = EquivariantConvSparseCoding(
            initial_dictionary,
            signal_array,
            self.code_type,
            lmbda,
            options["ECSC"],
            dimK=dimK,
            dimN=dimN,
        )
        dictionary_step = EquivariantConvMOD(
            None,
            signal_array,
            dictionary_size,
            self.equivariant_conv,
            self.block_ranges,
            options=options["wCMOD"],
            dimK=dimK,
            dimN=dimN,
            atom_constraints=self.atom_constraints,
        )

        iteration_config = dictlrn.IterStatsConfig(
            isfld=dictlearn_common.isfld(xmethod, dmethod, options),
            isxmap=dictlearn_common.isxmap(xmethod, options),
            isdmap=dictlearn_common.isdmap(dmethod),
            evlmap=dictlearn_common.evlmap(options["AccurateDFid"]),
            hdrtxt=dictlearn_common.hdrtxt(xmethod, dmethod, options),
            hdrmap=dictlearn_common.hdrmap(xmethod, dmethod, options),
            fmtmap={"It_X": "%4d", "It_D": "%4d"},
        )
        super().__init__(sparse_step, dictionary_step, options, iteration_config)

    def _validate_layout(self):
        expected_output = int(self.signal_type.size)
        expected_input = int(self.code_type.size)
        errors = []
        if self.cri.C != expected_output:
            errors.append(f"signal C={self.cri.C}, expected {expected_output}")
        if self.cri.Cd != expected_output:
            errors.append(f"dictionary Cd={self.cri.Cd}, expected {expected_output}")
        if self.cri.M != expected_input:
            errors.append(f"coefficient M={self.cri.M}, expected {expected_input}")
        if errors:
            raise ValueError(
                "ECDL/SPORCO field-layout mismatch: "
                + "; ".join(errors)
                + ". Preserve field components on the channel axis."
            )

    def getdict(self):
        """Return the final sampled dictionary in SPORCO layout."""

        return self.dstep.getdict()

    def getcoef(self):
        """Return final coefficient maps in SPORCO internal coordinates."""

        return self.xstep.getcoef()

    def get_centered_coef(self):
        """Return coefficients in filter-centred geometric coordinates."""

        return self.xstep.get_centered_coef()

    def restore_internal_phase(self, centered_coefficients: ArrayLike):
        """Map filter-centred codes back to internal correlation coordinates."""

        return self.xstep.restore_internal_phase(centered_coefficients)

    def get_atom_norms(self):
        """Return dimension-normalised complete-atom norms."""

        return complete_atom_norms(self.dstep.Y, self.atom_constraints)

    def get_weights(self):
        """Return a copy of the final E2CNN basis-expansion coefficients."""

        return np.array(self.dstep.Y, copy=True).reshape(-1)

    def reconstruct(self, dictionary=None, coefficients=None):
        """Reconstruct training signals from a dictionary and coefficient maps."""

        dictionary = self.getdict() if dictionary is None else dictionary
        coefficients = self.getcoef() if coefficients is None else coefficients
        dictionary_fft = rfftn(dictionary, self.xstep.cri.Nv, self.xstep.cri.axisN)
        coefficient_fft = rfftn(coefficients, self.xstep.cri.Nv, self.xstep.cri.axisN)
        if self.xstep.opt["CorrelationMode"]:
            dictionary_fft = np.conj(dictionary_fft)
        reconstruction_fft = inner(
            dictionary_fft, coefficient_fft, axis=self.xstep.cri.axisM
        )
        return irfftn(reconstruction_fft, self.xstep.cri.Nv, self.xstep.cri.axisN)

    def evaluate(self):
        """Return objective components for the current alternating iterate."""

        if not self.opt["AccurateDFid"]:
            return None
        dictionary_fft = rfftn(self.getdict(), self.xstep.cri.Nv, self.xstep.cri.axisN)
        coefficient_fft = rfftn(self.getcoef(), self.xstep.cri.Nv, self.xstep.cri.axisN)
        if self.xstep.opt["CorrelationMode"]:
            dictionary_fft = np.conj(dictionary_fft)
        residual_fft = (
            inner(dictionary_fft, coefficient_fft, axis=self.xstep.cri.axisM)
            - self.xstep.Sf
        )
        fidelity = (
            rfl2norm2(residual_fft, self.xstep.S.shape, axis=self.xstep.cri.axisN) / 2.0
        )
        regulariser = self.xstep.regulariser_value(self.getcoef())
        return {
            "DFid": fidelity,
            # Keep SPORCO's historical field name for iteration-table
            # compatibility.  For irreducible 2-D fields this value is the
            # corresponding weighted l2,1 term, not componentwise l1.
            "RegL1": regulariser,
            "ObjFun": fidelity + self.xstep.lmbda * regulariser,
        }
