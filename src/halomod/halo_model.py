"""
Main halo model module.

Contains Frameworks that combine all components necessary for halo model calculations
(eg. mass function, bias, concentration, halo profile).

Two main classes are provided: :class:`DMHaloModel` for dark-matter only halo models,
and :class:`TracerHaloModel` for halo models including a tracer population embedded in
the dark matter haloes, via a HOD.

The :class:`HaloModel` class is provided as an alias of :class:`TracerHaloModel`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from copy import copy

import numpy as np
import scipy.integrate as intg
from colossus.cosmology.cosmology import fromAstropy
from hmf import Cosmology, MassFunction, cached_quantity, parameter
from hmf._internals import get_mdl
from hmf.density_field import transfer_models as tm
from hmf.density_field.filters import TopHat
from scipy.interpolate import InterpolatedUnivariateSpline as spline
from scipy.optimize import brentq

# import hmf.tools as ht
from . import _references, tools
from .concentration import CMRelation
from .halo_exclusion import Exclusion, NoExclusion

#: The matter field that halomod asks Boltzmann-code transfer models (CAMB, CLASS) for
#: when ``transfer_params`` doesn't set ``matter_species``: CDM + baryons, excluding
#: massive neutrinos. See :attr:`DMHaloModel.transfer`.
DEFAULT_MATTER_SPECIES = "cb"

#: Transfer models whose ``matter_species`` halomod sets to
#: :data:`DEFAULT_MATTER_SPECIES` if the user doesn't. ``FromFile``/``FromArray`` are
#: not included, since a user's table need not have a CDM+baryon column.
_BOLTZMANN_TRANSFER_MODELS = tuple(
    getattr(tm, name) for name in ("CAMB", "CLASS") if hasattr(tm, name)
)


class DMHaloModel(MassFunction):
    r"""
    Dark-matter-only halo model class.

    This Framework is subclassed from hmf's ``MassFunction`` class, and operates in a
    similar manner.

    **kwargs: anything that can be used in the MassFunction class

    Notes
    -----
    **Massive neutrinos.** With a Boltzmann-code transfer model (``CAMB``, the
    default, or ``CLASS``), halomod computes the linear power spectrum of the
    CDM+baryon field, :math:`\delta_{\rm cb}`, unless ``transfer_params`` sets
    ``matter_species`` explicitly (see :attr:`transfer`). This is the field in which
    the halo mass function and halo bias are universal (Costanzi et al. 2013;
    Castorina et al. 2014), and it matches :attr:`mean_density0`, which excludes
    neutrinos. :attr:`sigma_8` still normalises the *total* matter field (hmf's
    ``sigma_8_species="tot"``), as Planck quotes it.

    As a consequence, the "matter" statistics -- :attr:`power`, :attr:`corr_linear_mm`,
    :attr:`power_auto_matter`, :attr:`corr_auto_matter` and the tracer--matter cross
    spectra of :class:`TracerHaloModel` -- describe the CDM+baryon field, not total
    matter. For the default Planck18 cosmology (one 0.06 eV neutrino), the CDM+baryon
    linear power is larger than the total-matter one by 0.3% at
    :math:`k = 0.01\,h/{\rm Mpc}`, rising to 0.9% at :math:`k \gtrsim 1\,h/{\rm Mpc}`
    (where it tends to :math:`(1 - f_\nu)^{-2}`, with :math:`f_\nu` the neutrino
    fraction of the matter density). For total-matter spectra (e.g. for lensing),
    pass ``transfer_params={"matter_species": "tot"}``, which also reproduces the results of
    hmf < 3.7; the mass function and bias then use the total field too. With
    massless neutrinos, or a transfer model without a ``matter_species`` parameter
    (e.g. ``EH``, ``BBKS``), the two fields are the same and this has no effect.
    """

    def __init__(
        self,
        rmin=0.01,
        rmax=120.0,
        rnum=100,
        rlog=True,
        dr_table=0.01,
        hm_logk_min=-2,
        hm_logk_max=2,
        hm_dlog10k=0.05,
        halo_profile_model="NFW",
        halo_profile_params=None,
        halo_concentration_model="Duffy08",
        halo_concentration_params=None,
        bias_model="Tinker10",
        bias_params=None,
        sd_bias_model=None,
        sd_bias_params=None,
        exclusion_model="NoExclusion",
        exclusion_params=None,
        colossus_params=None,
        hc_spectrum="linear",
        Mmin=0,
        Mmax=18,
        force_1halo_turnover=True,
        force_unity_dm_bias: bool = True,
        hmf_model: str | type | None = None,
        **hmf_kwargs,
    ):
        """
        Initializer for the class.

        Note that all `*_model` parameters can be a string or a class of the type
        described below. If a string, it should be the name of a class that must exist
        in the relevant module within `halomod`.

        Parameters
        ----------
        rmin : float or array-like, optional
            Minimum length scale over which to calculate correlations, in Mpc/h.
            Alternatively, if an array, this is used to specify the entire array of
            scales and `rmax`, `rnum` and `rlog` are ignored.
        rmax : float, optional
            Maximum length scale over which to calculate correlations, in Mpc/h
        rnum : int, optional
            The number of bins for correlation functions.
        rlog : bool, optional
            Whether the array of scales is regular in log-space.
        halo_profile_model: str or :class:`~profiles.Profile` subclass, optional
            The model for the density profile of the halos.
        halo_profile_params : dict, optional
            Parameters for the density profile model (see its docstring for details)
        halo_concentration_model : str or :class:`~concentration.CMRelation` subclass
            The model for the concentration-mass-redshift relation of the halos.
        halo_concentration_params : dict, optional
            Parameters for the concentration-mass relation (see its docstring for details)
        bias_model : str or :class:`~bias.Bias` subclass, optional
            The model of halo bias. Unless ``hmf_model`` is set explicitly, this also
            sets the mass function (see ``hmf_model``).
        bias_params : dict, optional
            Parameters for the bias model (see its docstring for details)
        sd_bias_model : str, None, or :class:`~bias.ScaleDepBias` subclass, optional
            A model for scale-dependent bias (as a function of `r`). Setting to None
            will use no scale-dependent bias.
        sd_bias_params : dict, optional
            Parameters for the scale-dependent bias model (see its docstring for details).
        exclusion_model : str, None or :class:`~halo_exclusion.Exclusion` subclass
            A model for how halo exclusion is calculated.
        exclusion_params : dict, optional
            Parameters for the halo exclusion model
        hc_spectrum : str, {'linear', 'nonlinear', 'filtered-nl', 'filtered-lin'}
            A choice for how the halo-centre power spectrum is defined. The "filtered"
            options arise from eg. Schneider, Smith et al. (2014).
        force_unity_dm_bias : bool
            At the largest scales, the DM should not be biased against itself, if all
            DM is in halos. That is, the effective bias of dark matter should be unity
            unless an alternative halo model is being used (eg. WDM). However, the
            integral that computes this bias is not in fact infinite, and may come short
            of unity (or, indeed, an unnormalized HMF/bias pair may be used). If this is
            set to true, the matter bias is forcibly renormalized to unity.
        hmf_model : str, None or :class:`~hmf.mass_function.fitting_functions.FittingFunction`
            The mass function fit. If None (the default), it is paired with
            ``bias_model``: the first model in ``bias_model.pair_hmf`` is used, or
            ``Tinker10`` if that is empty. The pairing is kept when ``bias_model`` is
            changed later with :meth:`update`, so that updating ``bias_model`` gives
            the same model as passing it to the constructor. An explicitly set
            ``hmf_model`` is kept when ``bias_model`` changes; set it to None again to
            go back to the paired model. Reading the ``hmf_model`` attribute always
            gives the model in use (never None), so a config written from this
            object names that model explicitly.

        Other Parameters
        ----------------
        All other parameters are passed to :class:`~MassFunction`. Note that for the
        ``CAMB`` and ``CLASS`` transfer models, ``transfer_params["matter_species"]``
        defaults to ``"cb"`` (CDM + baryons) in halomod; pass
        ``transfer_params={"matter_species": "tot"}`` for total matter. See
        :attr:`transfer`.
        """
        # bias_model must be set before hmf_model, which may be paired with it.
        self.bias_model, self.bias_params = bias_model, bias_params or {}

        super().__init__(Mmin=Mmin, Mmax=Mmax, hmf_model=hmf_model, **hmf_kwargs)

        # Initially save parameters to the class.
        self.halo_profile_model, self.halo_profile_params = (
            halo_profile_model,
            halo_profile_params or {},
        )
        self.halo_concentration_model, self.halo_concentration_params = (
            halo_concentration_model,
            halo_concentration_params or {},
        )

        self.sd_bias_model, self.sd_bias_params = sd_bias_model, sd_bias_params or {}
        self.exclusion_model, self.exclusion_params = (
            exclusion_model,
            exclusion_params or {},
        )

        # Note that these values are only chosen for accuracy, especially
        # for generating power spectra as hankel transforms.
        self._logr_table_min = -3
        self._logr_table_max = 2.5
        self.dr_table = dr_table

        self.rmin = rmin
        self.rmax = rmax
        self.rnum = rnum
        self.rlog = rlog

        self.hm_logk_min = hm_logk_min
        self.hm_logk_max = hm_logk_max
        self.hm_dlog10k = hm_dlog10k

        self.hc_spectrum = hc_spectrum
        self.force_1halo_turnover = force_1halo_turnover
        self.force_unity_dm_bias = force_unity_dm_bias
        self.colossus_params = colossus_params or {}

    def get_acknowledgments(self, flat: bool = False) -> dict[str, tuple[str, ...]] | list[str]:
        """Get the references to cite for the current setup of the halo model.

        This extends hmf's ``Framework.get_acknowledgments`` with an entry ``"halomod"``
        (the paper describing halomod), placed right after the ``"hmf"`` entry. The
        other entries hold the references of the model set on each ``*_model``
        parameter, e.g. ``"bias_model"``.

        Parameters
        ----------
        flat
            If True, return a single list of all the references with duplicates
            removed (keeping the first occurrence), e.g. for a paper's bibliography.

        Returns
        -------
        dict or list
            A dict mapping each source to a tuple of formatted citations, or a flat
            list of citations if ``flat`` is True.

        Examples
        --------
        >>> from halomod import TracerHaloModel
        >>> hm = TracerHaloModel(hod_model="Zheng05")
        >>> by_model = hm.get_acknowledgments()
        >>> by_model["hod_model"]  # the references of Zheng05
        >>> bibliography = hm.get_acknowledgments(flat=True)
        """
        return _references.get_acknowledgments(super().get_acknowledgments, flat)

    #: Whether ``hmf_model`` is paired with ``bias_model`` rather than set explicitly.
    #: This is False until ``hmf_model`` is first set (``bias_model`` is set first).
    _hmf_model_paired: bool = False

    def update(self, **kwargs: object) -> None:
        """Update parameters of the framework with kwargs.

        Parameters
        ----------
        **kwargs
            New values of parameters of the framework. Setting ``hmf_model`` to None
            pairs it with ``bias_model`` (see :class:`DMHaloModel`).
        """
        paired = self._hmf_model_paired
        try:
            super().update(**kwargs)
        except BaseException:
            # A failed update in hmf>=3.7 restores the old parameter values, which sets
            # hmf_model to the class it resolved to and so would mark it as explicit.
            # Keep it paired if it still holds the model paired with bias_model.
            if paired and self.hmf_model is self._paired_hmf_model(self.bias_model):
                self._hmf_model_paired = True
            raise

    @staticmethod
    def _paired_hmf_model(bias_model: type) -> type:
        """Return the mass function model paired with a bias model.

        Parameters
        ----------
        bias_model : :class:`~bias.Bias` subclass
            The bias model.

        Returns
        -------
        hmf_model : :class:`hmf.mass_function.fitting_functions.FittingFunction` subclass
            The first model in ``bias_model.pair_hmf``, or ``Tinker10`` if that is empty.
        """
        try:
            hmf_model = bias_model.pair_hmf[0]
        except IndexError:
            hmf_model = "Tinker10"
        return get_mdl(hmf_model, "BaseFittingFunction")

    # ===============================================================================
    # Parameters
    # ===============================================================================
    def validate(self):
        super().validate()
        if not hasattr(self.rmin, "__len__"):
            assert self.rmin < self.rmax, f"rmin >= rmax: {self.rmin}, {self.rmax}"
        assert len(self.r) > 0, "r has length zero!"
        assert self.hm_logk_min < self.hm_logk_max, (
            f"hm_logk_min >= hm_logk_max: {self.hm_logk_min}, {self.hm_logk_max}"
        )
        assert len(self.k_hm) > 0, "k_hm has length zero!"
        assert self._logr_table_min < self._logr_table_max, (
            f"_logr_table_min >= logr_table_max: {self._logr_table_min}, {self._logr_table_max}"
        )

    @parameter("model")
    def hmf_model(self, val: str | type | None) -> type:
        r"""
        A model to use as the fitting function :math:`f(\sigma)`.

        If set to None, the model paired with ``bias_model`` is used, and it follows
        later changes of ``bias_model``. The value read back is always the model in use.

        :type: str, None or `hmf.fitting_functions.FittingFunction` subclass
        """
        if val is None:
            self._hmf_model_paired = True
            return self._paired_hmf_model(self.bias_model)

        self._hmf_model_paired = False
        return get_mdl(val, "BaseFittingFunction")

    @parameter("model")
    def bias_model(self, val: str | type) -> type:
        """Bias Model.

        If ``hmf_model`` is paired with the bias model (i.e. it was not set
        explicitly), changing the bias model also changes ``hmf_model``.
        """
        val = get_mdl(val, "Bias")
        if self._hmf_model_paired:
            # Set the paired hmf_model as a side effect, without the warning and
            # validation of setting a parameter directly (the caller does those).
            validate = self._validate
            self._validate = False
            try:
                self.hmf_model = self._paired_hmf_model(val)
            finally:
                self._validate = validate
            self._hmf_model_paired = True
        return val

    @parameter("param")
    def bias_params(self, val):
        """Dictionary of parameters for the Bias model."""
        val = val or {}
        assert isinstance(val, dict)
        return val

    @parameter("switch")
    def hc_spectrum(self, val):
        """The spectrum with which the halo-centre power spectrum is identified.

        Choices are 'linear', 'nonlinear', 'filtered-lin' or 'filtered-nl'.
        'filtered' spectra are filtered with a real-space top-hat window
        function at a scale of 2 Mpc/h, which ensures that haloes
        do not overlap on scales small than this.
        """
        if val not in ["linear", "nonlinear", "filtered-lin", "filtered-nl"]:
            raise ValueError(
                "hc_spectrum must be one of linear, nonlinear, filtered-lin and filtered-nl"
            )
        return val

    @parameter("model")
    def halo_profile_model(self, val):
        """The halo density halo_profile model."""
        return get_mdl(val, "Profile")

    @parameter("param")
    def halo_profile_params(self, val):
        """Dictionary of parameters for the Profile model."""
        val = val or {}
        assert isinstance(val, dict)
        return val

    @parameter("model")
    def halo_concentration_model(self, val):
        """A halo_concentration-mass relation."""
        return get_mdl(val, CMRelation)

    @parameter("param")
    def halo_concentration_params(self, val):
        """Dictionary of parameters for the concentration model."""
        val = val or {}
        assert isinstance(val, dict)
        return val

    @parameter("switch")
    def rmin(self, val):
        """Minimum length scale."""
        return val

    @parameter("res")
    def rmax(self, val):
        """Maximum length scale."""
        val = float(val)
        if val > 10**self._logr_table_max:
            warnings.warn(
                "rmax is larger than the interpolation table maximum "
                f"[{10**self._logr_table_max:.2e}]. Larger values will yield zero "
                "correlation.",
                stacklevel=2,
            )
        return val

    @parameter("res")
    def rnum(self, val):
        """Number of r bins."""
        return int(val)

    @parameter("option")
    def rlog(self, val):
        """If True, r bins are logarithmically distributed."""
        return bool(val)

    @parameter("res")
    def dr_table(self, val):
        """The width of r bin."""
        return float(val)

    @parameter("res")
    def hm_dlog10k(self, val):
        """The width of k bin in log10."""
        return float(val)

    @parameter("res")
    def hm_logk_min(self, val):
        """The minimum k bin in log10."""
        return float(val)

    @parameter("res")
    def hm_logk_max(self, val):
        """The maximum k bin in log10."""
        return float(val)

    @parameter("model")
    def sd_bias_model(self, val):
        """Model of Scale Dependant Bias."""
        if val is None:
            return None
        else:
            return get_mdl(val, "ScaleDepBias")

    @parameter("param")
    def sd_bias_params(self, val):
        """Dictionary of parameters for Scale Dependant Bias."""
        val = val or {}
        assert isinstance(val, dict)
        return val

    @parameter("switch")
    def force_1halo_turnover(self, val):
        """Suppress 1-halo power on scales larger than a few virial radii."""
        return bool(val)

    @parameter("switch")
    def force_unity_dm_bias(self, val: bool) -> bool:
        """Whether to force the large-scale effective bias of matter to unity.

        If all dark matter is in halos, the matter should not be biased against
        itself on the largest scales, i.e. its effective bias should be unity.
        The numerical integral over the halo mass function and bias does not
        reach unity exactly (it is over a finite mass range, and the HMF/bias pair
        may not be normalized), so if this is True, :attr:`bias_effective_matter`
        is set to unity and the 2-halo matter terms are renormalized accordingly.
        If False, the naive integral is used without any renormalization.

        Parameters
        ----------
        val : bool
            The value of the switch.

        Returns
        -------
        bool
            The value coerced to a ``bool``.
        """
        return bool(val)

    @parameter("model")
    def exclusion_model(self, val):
        """A string identifier for the type of halo exclusion used (or None)."""
        if val is None:
            val = "NoExclusion"
        return get_mdl(val, "Exclusion")

    @parameter("param")
    def colossus_params(self, val):
        """Options for colossus cosmology not set/derived in the astropy cosmology."""
        val = val or {}
        assert isinstance(val, dict)
        return val

    @parameter("param")
    def exclusion_params(self, val):
        """Dictionary of parameters for the Exclusion model."""
        val = val or {}
        assert isinstance(val, dict)
        return val

    # ===========================================================================
    # Basic Quantities
    # ===========================================================================
    @cached_quantity
    def transfer(self):
        """The instantiated transfer model.

        This is hmf's ``Transfer.transfer``, except that for the Boltzmann-code models
        ``CAMB`` and ``CLASS``, ``matter_species`` defaults to
        :data:`DEFAULT_MATTER_SPECIES` (``"cb"``, CDM + baryons) when
        :attr:`transfer_params` doesn't set it (or sets it to ``None``). hmf's own
        default is also ``"cb"``, but it warns about it whenever the cosmology has
        massive neutrinos; halomod makes the choice explicitly instead. An explicit
        ``matter_species`` in :attr:`transfer_params` is always used as given, and other
        transfer models receive :attr:`transfer_params` unchanged.

        See the Notes of :class:`DMHaloModel` for what this means for the "matter"
        statistics.
        """
        params = dict(self.transfer_params)
        if (
            issubclass(self.transfer_model, _BOLTZMANN_TRANSFER_MODELS)
            and params.get("matter_species") is None
        ):
            params["matter_species"] = DEFAULT_MATTER_SPECIES
        return self.transfer_model(self.cosmo, **params)

    @cached_quantity
    def _r_table(self):
        """A high-resolution, high-range table of r values for internal interpolation."""
        return 10 ** np.arange(self._logr_table_min, self._logr_table_max, self.dr_table)

    @cached_quantity
    def colossus_cosmo(self):
        """
        An instance of a COLOSSUS cosmology, which can be used to perform various
        COLOSSUS operations.

        It is built from :attr:`cosmo` with COLOSSUS's ``fromAstropy``, using
        :attr:`sigma_8` and :attr:`n` for the power spectrum normalization and tilt,
        and passing :attr:`colossus_params` through as extra COLOSSUS parameters.
        As with any COLOSSUS cosmology created this way, it is also set as the
        current global COLOSSUS cosmology.

        Notes
        -----
        COLOSSUS does not model massive neutrinos. If :attr:`cosmo` has them (as
        the default ``Planck18`` does), COLOSSUS emits a ``UserWarning`` and ignores
        them.
        """
        return fromAstropy(
            astropy_cosmo=self.cosmo,
            sigma8=self.sigma_8,
            ns=self.n,
            cosmo_name="custom",
            **self.colossus_params,
        )

    @cached_quantity
    def k_hm(self):
        """The wave-numbers at which halo-model power spectra are calculated.

        Typically smaller in range than k for linear theory.
        """
        return 10 ** np.arange(self.hm_logk_min, self.hm_logk_max, self.hm_dlog10k)

    @cached_quantity
    def r(self):
        """Scales at which correlation functions are computed [Mpc/h]."""
        if hasattr(self.rmin, "__len__"):
            return np.array(self.rmin)
        elif self.rlog:
            return np.exp(np.linspace(np.log(self.rmin), np.log(self.rmax), self.rnum))
        else:
            return np.linspace(self.rmin, self.rmax, self.rnum)

    @cached_quantity
    def bias(self):
        """The halo bias as a function of halo mass."""
        # Only compute the optional inputs the model uses: mass_nonlinear is undefined
        # at high redshift, and would otherwise raise for every bias model.
        requires = getattr(self.bias_model, "requires", ())
        return self.bias_model(
            nu=self.nu2,
            delta_c=self.delta_c,
            m=self.m,
            mstar=self.mass_nonlinear if "mstar" in requires else None,
            delta_halo=self.halo_overdensity_mean,
            n=self.n,
            cosmo=self.cosmo,
            sigma_8=self.sigma_8,
            n_eff=self.n_eff if "n_eff" in requires else None,
            **self.bias_params,
        )

    @cached_quantity
    def halo_concentration(self):
        """The concentration-mass relation."""
        this_filter = copy(self.filter)
        this_filter.power = self._power0
        this_profile = self.halo_profile_model(
            cm_relation=None,
            mdef=self.mdef,
            z=self.z,
            nu_fn=self.nu_fn,
            **self.halo_profile_params,
        )

        return self.halo_concentration_model(
            filter0=this_filter,
            growth=self.growth,
            delta_c=self.delta_c,
            profile=this_profile,
            cosmo=Cosmology(cosmo_model=self.cosmo),
            mdef=self.mdef,
            sigma_8=self.sigma_8,
            ns=self.n,
            **self.halo_concentration_params,
        )

    @cached_quantity
    def halo_profile(self):
        """A class containing the elements necessary to calculate halo halo_profile quantities."""
        return self.halo_profile_model(
            cm_relation=self.halo_concentration,
            mdef=self.mdef,
            z=self.z,
            nu_fn=self.nu_fn,
            **self.halo_profile_params,
        )

    @cached_quantity
    def sd_bias(self):
        """A class containing relevant methods to calculate scale-dependent bias corrections."""
        if self.sd_bias_model is None:
            return None
        else:
            return self.sd_bias_model(
                self.corr_halofit_mm_fnc(self._r_table), **self.sd_bias_params
            )

    @cached_quantity
    def halo_bias(self):
        """Halo bias."""
        return self.bias.bias()

    @cached_quantity
    def cmz_relation(self):
        """Concentration-mass-redshift relation."""
        return self.halo_concentration.cm(self.m, self.z)

    # ===========================================================================
    # Halo/DM Statistics
    # ===========================================================================
    @cached_quantity
    def sd_bias_correction(self):
        """Return the correction for scale dependancy of bias."""
        if self.sd_bias is not None:
            return self.sd_bias.bias_scale()
        else:
            return None

    @cached_quantity
    def _power_halo_centres_fnc(self):
        """
        Power spectrum of halo centres, unbiased.

        Notes
        -----
        This defines the halo-centre power spectrum, which is a part of the 2-halo
        term calculation. Formally, we make the assumption that the halo-centre
        power spectrum is linearly biased, and this function returns

        .. math :: P^{hh}_c (k) /(b_1(m_1)b_2(m_2))

        """
        if self.hc_spectrum == "filtered-lin":
            f = TopHat(None, None)
            p = self.power * f.k_space(self.k * 2.0)
            first_zero = np.where(p <= 0)[0][0]
            p[first_zero:] = 0
            return tools.ExtendedSpline(
                self.k,
                p,
                lower_func=self.linear_power_fnc,
                upper_func=tools._zero,
                match_lower=False,
            )
        elif self.hc_spectrum == "filtered-nl":
            f = TopHat(None, None)
            p = self.nonlinear_power * f.k_space(self.k * 3.0)
            first_zero = np.where(p <= 0)[0][0]
            p[first_zero:] = 0
            return tools.ExtendedSpline(
                self.k,
                p,
                lower_func=self.nonlinear_power_fnc,
                upper_func=tools._zero,
                match_lower=False,
            )
        elif self.hc_spectrum == "linear":
            return self.linear_power_fnc
        elif self.hc_spectrum == "nonlinear":
            warnings.warn(
                "Using halofit for tracer stats is only valid up to"
                + " quasi-linear scales k<~1 (h/Mpc).",
                stacklevel=2,
            )
            return self.nonlinear_power_fnc
        else:
            raise ValueError("hc_spectrum was specified incorrectly!")

    @cached_quantity
    def linear_power_fnc(self):
        """A callable returning the linear power as a function of k (in h/Mpc)."""
        return tools.ExtendedSpline(
            self.k,
            self.power,
            lower_func=tools._PowerLawK(self.n),
            upper_func="power_law",
            domain=(0, np.inf),
        )

    @cached_quantity
    def nonlinear_power_fnc(self):
        """A callable returning the nonlinear (halofit) power as a function of k (in h/Mpc)."""
        return tools.ExtendedSpline(
            self.k,
            self.nonlinear_power,
            lower_func=tools._PowerLawK(self.n),
            upper_func="power_law",
            domain=(0, np.inf),
        )

    @cached_quantity
    def corr_linear_mm_fnc(self):
        """A callable returning the linear auto-correlation function of dark matter."""
        corr = tools.hankel_transform(self.linear_power_fnc, self._r_table, "r")
        return tools.ExtendedSpline(
            self._r_table,
            corr,
            lower_func="power_law",
            upper_func=tools._zero,
        )

    @cached_quantity
    def corr_linear_mm(self):
        """The linear auto-correlation function of dark matter."""
        return self.corr_linear_mm_fnc(self.r)

    @cached_quantity
    def corr_halofit_mm_fnc(self):
        """A callable returning the nonlinear auto-correlation function of dark matter."""
        corr = tools.hankel_transform(self.nonlinear_power_fnc, self._r_table, "r")
        return tools.ExtendedSpline(
            self._r_table,
            corr,
            lower_func="power_law",
            upper_func=tools._zero,
        )

    @cached_quantity
    def corr_halofit_mm(self):
        """The nonlinear (from halofit) auto-correlation function of dark matter."""
        return self.corr_halofit_mm_fnc(self.r)

    @cached_quantity
    def _corr_mm_base_fnc(self):
        """A callable returning the matter correlation function used throughout the calculations."""
        if self.hc_spectrum == "linear":
            return self.corr_linear_mm_fnc
        elif self.hc_spectrum in ["nonlinear", "filtered-nl"]:
            return self.corr_halofit_mm_fnc

    def power_hh(self, k, mmin=None, mmax=None, mmin2=None, mmax2=None):
        """
        The halo-centre power spectrum of haloes in a given mass range.

        The power of a given pair of halo masses is assumed to be linearly biased,
        :math:`P_hh(k) = b(m_1)b(m_2)P_{lin}(k)`

        Parameters
        ----------
        k : np.ndarray
            Array of wavenumbers. Units h/Mpc.
        mmin : real, default :attr:`.Mmin`
            The minimum halo mass of the range (for the first of the halo pairs).
            Note: masses here are log10 masses.
        mmax : real, default :attr:`.Mmax`
            The maximum halo mass of the range (for the first of the halo pairs).
            If a single halo mass is desired, set mmax==mmin.
        mmin2 : real, default `None`
            The minimum halo mass of the range (for the second of the halo pairs).
            By default, takes the same value as `mmin`.
        mmax : real, default `None`
            The maximum halo mass of the range (for the second of the halo pairs).
            By default, takes the same value as `mmax`.
        """
        if mmin is None:
            mmin = self.Mmin
        if mmax is None:
            mmax = self.Mmax
        if mmin2 is None:
            mmin2 = mmin
        if mmax2 is None:
            mmax2 = mmax

        if mmin == mmax or mmin2 == mmax2:
            spl = spline(np.log10(self.m), self.bias)

        def get_b(mn, mx):
            if mn == mx:
                return spl(mn)

            mask = np.logical_and(self.m >= 10**mn, self.m <= 10**mx)
            return intg.simpson(
                self.halo_bias[mask] * self.dndm[mask], x=self.m[mask]
            ) / intg.simpson(self.dndm[mask], x=self.m[mask])

        return get_b(mmin, mmax) * get_b(mmin2, mmax2) * self._power_halo_centres_fnc(k)

    # ===========================================================================
    # Halo Profile cached quantities
    # ===========================================================================
    @cached_quantity
    def halo_profile_ukm(self):
        """Mass-normalised fourier halo profile, with shape (len(k), len(m))."""
        return self.halo_profile.u(self.k, self.m, c=self.cmz_relation)

    @cached_quantity
    def halo_profile_rho(self):
        """Mass-normalised halo density profile, with shape (len(r), len(m))."""
        return self.halo_profile.rho(self._r_table, self.m, norm="m", c=self.cmz_relation)

    @cached_quantity
    def halo_profile_lam(self):
        """Mass-normalised halo profile self-convolution, with shape (len(r), len(m))."""
        if self.halo_profile.has_lam:
            return self.halo_profile.lam(self._r_table, self.m, c=self.cmz_relation)
        else:
            return None

    # ===========================================================================
    # 2-point DM statistics
    # ===========================================================================
    def _do_1halo_integral(self, max_mmin, integrand, mean_dens):
        """Do the 1-halo integral for some quantity, doing the turnover trick."""
        dens_min = 4 * np.pi * self.mean_density0 * self.halo_overdensity_mean / 3
        p = np.zeros_like(self.k)
        for i, (k, integ) in enumerate(zip(self.k, integrand)):
            if self.force_1halo_turnover:
                r = np.pi / k / 10  # The 10 is a complete heuristic hack.
                mmin = max(max_mmin, dens_min * r**3)
            else:
                mmin = max_mmin

            p[i] = tools.spline_integral(self.m, integ, xmin=mmin)

        return p / mean_dens**2

    @cached_quantity
    def power_1h_auto_matter_fnc(self):
        """A callable returning the halo model 1-halo DM auto-power spectrum."""
        p = self._do_1halo_integral(
            max_mmin=self.m[0],
            integrand=self.dndm * self.m**2 * self.halo_profile_ukm**2,
            mean_dens=self.mean_density0,
        )

        return tools.ExtendedSpline(
            self.k,
            p,
            lower_func=tools._zero if self.force_1halo_turnover else "boundary",
            upper_func="power_law",
        )

    @cached_quantity
    def power_1h_auto_matter(self):
        """The halo model-derived nonlinear 1-halo dark matter auto-power spectrum."""
        return self.power_1h_auto_matter_fnc(self.k_hm)

    @cached_quantity
    def corr_1h_auto_matter_fnc(self):
        """A callable returning the halo model 1-halo DM auto-correlation function."""
        if self.halo_profile.has_lam:
            lam = self.halo_profile_lam
            integrand = self.dndm * self.m**3 * lam

            table = (
                intg.trapezoid(integrand, dx=np.log(10) * self.dlog10m) / self.mean_density0**2 - 1
            )
        else:
            table = tools.hankel_transform(self.power_1h_auto_matter_fnc, self._r_table, "r")

        return tools.ExtendedSpline(
            self._r_table,
            table,
            lower_func="power_law",
            upper_func=tools._zero,
        )

    @cached_quantity
    def corr_1h_auto_matter(self):
        """The halo model 1-halo dark matter auto-correlation function."""
        return self.corr_1h_auto_matter_fnc(self.r)

    @cached_quantity
    def _matter_exclusion(self):
        densityfunc = self.dndm * self.m / self.mean_density_in_halos

        if self.sd_bias_model is not None:
            bias = np.outer(self.sd_bias_correction, self.halo_bias)
        else:
            bias = self.halo_bias

        return self.exclusion_model(
            m=self.m,
            density=densityfunc,
            power_integrand=densityfunc * self.halo_profile_ukm,
            bias=bias,
            r=self._r_table,
            halo_density=self.halo_overdensity_mean * self.mean_density0,
            **self.exclusion_params,
        )

    def _get_power_2h_primitive(
        self,
        exclusion: Exclusion,
        effective_bias: float,
        debias: bool = True,
    ) -> tuple[Callable, np.ndarray]:
        """Get the 2-halo term of an auto-power spectrum.

        This is 'primitive' because it can be 2D, i.e. it can have an r-based scale
        dependence based either on scale dependent bias or halo exclusion.
        """
        # Instead of having a 2D function here we *could* just get the r-based functions
        # in k-space and convolve them. But I'm not sure that's a more efficient option.
        intg = exclusion.integrate()
        phh = self._power_halo_centres_fnc(self.k)

        # See Tinker+05 Appendix B for details on using the modified density in halo
        # exclusion models.
        intg = (intg.T * exclusion.density_mod).T

        # Now, we need to debias the results. Mostly, this is for DM correlations, and
        # the point is that even if one uses a perfect pair of HMF/bias, the numerical
        # integral of m*dndm*bias might not equal the mean density, just because we use
        # a limited range. So, we normalize this so that we definitely have a unity bias.
        # For tracer power spectra, the effective bias passed in should not be unity, but
        # instead should fix itself to the numerically-calculated effective bias.
        if debias:
            bias = exclusion.bias[-1] if exclusion.bias.ndim == 2 else exclusion.bias

            eff_bias = tools.spline_integral(exclusion.m, exclusion.density * bias, log=True)
            intg *= (effective_bias / eff_bias) ** 2

        if intg.ndim == 2:
            return [
                tools.ExtendedSpline(
                    self.k,
                    x * phh,
                    lower_func=self.linear_power_fnc,
                    match_lower=True,
                    upper_func="power_law"
                    if (self.exclusion_model == NoExclusion and "filtered" not in self.hc_spectrum)
                    else tools._zero,
                )
                for i, x in enumerate(intg)
            ]
        else:
            return tools.ExtendedSpline(
                self.k,
                intg * phh,
                lower_func=self.linear_power_fnc,
                match_lower=True,
                upper_func="power_law"
                if (self.exclusion_model == NoExclusion and "filtered" not in self.hc_spectrum)
                else tools._zero,
            )

    def _get_corr_2h_auto_fnc(
        self, exclusion: Exclusion, effective_bias, debias=True
    ) -> Callable[[float | np.ndarray], float | np.ndarray]:
        """Get a callable returning the 2-halo term of an auto-correlation."""
        power_primitive = self._get_power_2h_primitive(exclusion, effective_bias, debias=debias)

        if len(power_primitive) == 1:
            # In the case that there is no scale-dependence from SD bias or exclusion
            power_primitive = power_primitive[0]

        # Need to set h smaller here because this might need to be transformed back
        # to power.
        corr = tools.hankel_transform(power_primitive, self._r_table, "r", h=1e-4)

        lower_func = "power_law" if isinstance(Exclusion, NoExclusion) else tools._zero
        return tools.ExtendedSpline(
            self._r_table, corr, lower_func=lower_func, upper_func=tools._zero
        )

    @cached_quantity
    def corr_2h_auto_matter_fnc(
        self,
    ) -> Callable[[float | np.ndarray], float | np.ndarray]:
        """A callable returning the 2-halo term of the matter auto-correlation at arbitrary k."""
        tools.norm_warn(self)
        return self._get_corr_2h_auto_fnc(
            self._matter_exclusion,
            self.bias_effective_matter,
            debias=self.force_unity_dm_bias,
        )

    @cached_quantity
    def corr_2h_auto_matter(
        self,
    ) -> Callable[[float | np.ndarray], float | np.ndarray]:
        """The 2-halo term of the matter auto-correlation."""
        return self.corr_2h_auto_matter_fnc(self.r)

    def _get_power_2h_auto_fnc(self, exclusion, effective_bias, debias=True):
        """Get the halo model 2-halo matter auto-power spectrum."""
        if self.exclusion_model is NoExclusion and self.sd_bias_model is None:
            # Here we have a 1D primitive power, so we can just return it.
            return self._get_power_2h_primitive(exclusion, effective_bias, debias=debias)[0]

        # Otherwise, first calculate the correlation function.
        corr = self._get_corr_2h_auto_fnc(exclusion, effective_bias, debias=debias)
        out = tools.hankel_transform(corr, self.k, "k", h=0.001)

        # Everything below about k=1e-2 is essentially just the linear power biased,
        # and the hankel transform stops working at some small k.
        mask = self.k_hm < 1e-2
        if np.any(mask):
            warnings.warn(
                "power_2h_auto_tracer for k < 1e-2 is not computed directly, but "
                "is rather just the linear power * effective bias.",
                stacklevel=2,
            )
            out[mask] = self.power[mask] * effective_bias

        return tools.ExtendedSpline(self.k, out, lower_func="power_law", upper_func=tools._zero)

    @cached_quantity
    def power_2h_auto_matter_fnc(self) -> np.ndarray:
        """Return the halo model 2-halo matter auto-power spectrum at k."""
        tools.norm_warn(self)
        return self._get_power_2h_auto_fnc(
            self._matter_exclusion,
            self.bias_effective_matter,
            debias=self.force_unity_dm_bias,
        )

    @cached_quantity
    def power_2h_auto_matter(self) -> np.ndarray:
        """The halo model 2-halo matter auto-power spectrum at :attr:`k_hm`."""
        return self.power_2h_auto_matter_fnc(self.k_hm)

    @cached_quantity
    def corr_auto_matter_fnc(self):
        """A callable returning the halo-model DM auto-correlation function."""
        return tools._SumCallable(
            self.corr_1h_auto_matter_fnc, self.corr_2h_auto_matter_fnc, offset=1
        )

    @cached_quantity
    def corr_auto_matter(self):
        """The halo-model-derived nonlinear dark matter auto-correlation function."""
        return self.corr_auto_matter_fnc(self.r)

    @cached_quantity
    def power_auto_matter_fnc(self):
        """A callable returning the halo-model DM auto-power spectrum."""
        return tools._SumCallable(self.power_1h_auto_matter_fnc, self.power_2h_auto_matter_fnc)

    @cached_quantity
    def power_auto_matter(self):
        """The halo-model-derived nonlinear dark power auto-power spectrum."""
        return self.power_auto_matter_fnc(self.k_hm)

    def _get_naive_bias_effective(self, density, mean_density, mmin=None):
        return tools.spline_integral(self.m, density, xmin=mmin, log=True) / mean_density

    @cached_quantity
    def bias_effective_matter(self) -> float:
        """The effective bias of matter in DM halos.

        This *should* be unity for models in which all dark matter is encapsulated in
        halos. However, sometimes the pair of HMF/bias models chosen are not pairs
        in the peak-background split sense, and will not (even in principle) yield an
        integral of unity. Also, even when in principle the value should be unity, the
        numerical integral is over a limited range of mass, and will generally not
        account for all the mass in the Universe.

        To account for this, if :attr:`force_unity_dm_bias` is True, the returned
        bias will be unity if the bias/HMF models are a pair. If they are not a pair,
        we still somewhat account for the limited mass range by returning the integral
        normalized by the mean density in halos greater than our minimum mass.

        If :attr:`force_unity_dm_bias` is False, none of these fudges are performed.
        """
        # If we have a normalized HMF and its bias pair, it's always unity.
        if self.force_unity_dm_bias:
            return 1.0

        return self._get_naive_bias_effective(
            self.m * self.dndm * self.halo_bias, self.mean_density_in_halos
        )

    @cached_quantity
    def mean_density_in_halos(self):
        return self.rho_gtm[0]


class TracerHaloModel(DMHaloModel):
    """
    Describe spatial statistics of a tracer population (eg. galaxies) using a HOD.

    All of the quantities in :class:`~DMHaloModel` are available here, with the addition
    of several more explicitly for the tracer population, including cross-correlations.

    Note that the flexibility of prescribing different models for the tracer population
    than the underlying DM halo population is afforded for such components as the
    profile and concentration-mass relation. By default,these are set to be the same as
    the DM models. This may be useful if eg. galaxies are not expected to trace
    the underlying dark matter density within a halo.

    Note that all `*_model` parameters can be a string or a class of the type
    described below. If a string, it should be the name of a class that must exist
    in the relevant module within ``halomod``.

    Parameters
    ----------
    hod_model : str or :class:`~hod.HOD` subclass, optional
        A model for the halo occupation distribution.
    hod_params : dict, optional
        Parameters for the HOD model.
    tracer_profile_model : str or :class:`~profiles.Profile` subclass, optional
        A density profile model for the abundance of the tracer within haloes of a
        given mass.
    tracer_profile_params : dict, optional
        Parameters for the tracer density profile model.
    tracer_concentration_model : str or :class:`~concentration.CMRelation` subclass, optional
        A concentration-mass relation supporting the tracer profile.
    tracer_concentration_params : dict, optional
        Parameters for the tracer CM relation.
    tracer_density: float, optional
        Total density of the tracer, in the units specified by the HOD model. This
        can be used to set the minimum halo mass of the HOD.

    Other Parameters
    ----------------
    All other parameters are passed to :class:`~DMHaloModel`.
    """

    def __init__(
        self,
        hod_model="Zehavi05",
        hod_params=None,
        tracer_profile_model=None,
        tracer_profile_params=None,
        tracer_concentration_model=None,
        tracer_concentration_params=None,
        tracer_density=None,
        **halomodel_kwargs,
    ):
        super().__init__(**halomodel_kwargs)

        # Initially save parameters to the class.
        self.hod_params = hod_params or {}
        self.hod_model = hod_model
        self.tracer_profile_model, self.tracer_profile_params = (
            tracer_profile_model,
            tracer_profile_params or {},
        )
        self.tracer_concentration_model, self.tracer_concentration_params = (
            tracer_concentration_model,
            tracer_concentration_params or {},
        )

        # A special argument, making it possible to define M_min by mean density
        self.tracer_density = tracer_density

        # Find mmin if we want to
        if tracer_density is not None:
            mmin = self._find_m_min(tracer_density)
            self.hod_params = {"M_min": mmin}

    def update(self, **kwargs):
        """Updates any parameter passed."""
        if "tracer_density" in kwargs:
            self.tracer_density = kwargs.pop("tracer_density")
        elif "hod_params" in kwargs and "M_min" in kwargs["hod_params"]:
            self.tracer_density = None

        super().update(**kwargs)

        if self.tracer_density is not None:
            mmin = self._find_m_min(self.tracer_density)
            self.hod_params = {"M_min": mmin}

    # ===============================================================================
    # Parameters
    # ===============================================================================
    def validate(self):
        super().validate()
        assert np.sum(self._tm) > 1, "the HOD model you've supplied masks out all given masses!"

    @parameter("param")
    def tracer_density(self, val):
        """Mean density of the tracer, ONLY if passed directly."""
        return val

    @parameter("param")
    def hod_params(self, val: dict):
        """Dictionary of parameters for the HOD model."""
        val = val or {}
        assert isinstance(val, dict)
        return val

    @parameter("model")
    def hod_model(self, val):
        """:class:`~hod.HOD` class."""
        return get_mdl(val, "HOD")

    @parameter("param")
    def tracer_profile_params(self, val: dict):
        """Dictionary of parameters for the tracer Profile model."""
        val = val or {}
        assert isinstance(val, dict)
        return val

    @parameter("model")
    def tracer_profile_model(self, val):
        """The tracer density halo_profile model."""
        if val is None:
            return val
        return get_mdl(val, "Profile")

    @parameter("model")
    def tracer_concentration_model(self, val):
        """The tracer concentration-mass relation."""
        if val is None:
            return val
        return get_mdl(val, CMRelation)

    @parameter("param")
    def tracer_concentration_params(self, val):
        """Dictionary of parameters for tracer concentration-mass relation."""
        val = val or {}
        assert isinstance(val, dict)
        return val

    @parameter("switch")
    def force_1halo_turnover(self, val):
        """Suppress 1-halo power on scales larger than a few virial radii."""
        return bool(val)

    # ===========================================================================
    # Basic Quantities
    # ===========================================================================
    # THE FOLLOWING IS LEFT IN AS A REMINDER NEVER TO DO IT
    # CHANGING THE MINIMUM MASS DYNAMICALLY DESTROYS MANY THINGS, LIKE THE ABILITY TO
    # CROSS-CORRELATE TWO CLASSES.
    # @cached_quantity
    # def mmin(self):
    #     "This is the true minimum mass for this framework"
    #     return min(self.Mmin, self.hod.mmin)
    #
    # @cached_quantity
    # def m(self):
    #     return 10 ** np.arange(self.mmin, self.Mmax, self.dlog10m)

    @cached_quantity
    def _tm(self):
        """
        A tracer mask -- i.e. a mask on mass which restricts the range to those where
        the tracer exists for the given HOD.
        """
        if self.hod.mmin is None:
            return self.m >= self.m.min()

        if self.hod.mmin < self.Mmin:
            warnings.warn(
                "The HOD is defined to lower masses than currently calculated. "
                "Please set Mmin lower.",
                stacklevel=2,
            )

        return self.m >= 10**self.hod.mmin

    @cached_quantity
    def tracer_concentration(self):
        """Concentration-mass relation model instance."""
        if self.tracer_concentration_model is None:
            return self.halo_concentration

        this_filter = copy(self.filter)
        this_filter.power = self._power0

        if self.tracer_profile_model is None:
            this_profile = self.halo_profile_model(
                cm_relation=None,
                mdef=self.mdef,
                z=self.z,
                nu_fn=self.nu_fn,
                **self.halo_profile_params,
            )
        else:
            # Need to get the tracer profile params if it wasn't given.
            # If we have the same tracer and halo profiles, use the halo profile
            # params. Otherwise, don't give any params.
            if (
                not self.tracer_profile_params
                and self.tracer_profile_model == self.halo_profile_model
            ):
                tr_params = self.halo_profile_params
            else:
                tr_params = self.tracer_profile_params

            this_profile = self.tracer_profile_model(
                cm_relation=None,
                mdef=self.mdef,
                z=self.z,
                nu_fn=self.nu_fn,
                **tr_params,
            )

        if (
            not self.tracer_concentration_params
            and self.tracer_concentration_model == self.halo_concentration_model
        ):
            tr_params = self.halo_concentration_params
        else:
            tr_params = self.tracer_concentration_params

        return self.tracer_concentration_model(
            cosmo=Cosmology(self.cosmo),
            filter0=this_filter,
            growth=self.growth,
            delta_c=self.delta_c,
            profile=this_profile,
            mdef=self.mdef,
            sigma_8=self.sigma_8,
            ns=self.n,
            **tr_params,
        )

    @cached_quantity
    def tracer_cmz_relation(self):
        """The concentrations corresponding to :meth:`m`."""
        return self.tracer_concentration.cm(self.m, self.z)

    @cached_quantity
    def tracer_profile(self):
        """Object to calculate quantities of the tracer profile."""
        if self.tracer_profile_model is None:
            return self.halo_profile

        if not self.tracer_profile_params and self.tracer_profile_model == self.halo_profile_model:
            tr_params = self.halo_profile_params
        else:
            tr_params = self.tracer_profile_params

        return self.tracer_profile_model(
            cm_relation=self.tracer_concentration,
            mdef=self.mdef,
            z=self.z,
            nu_fn=self.nu_fn,
            **tr_params,
        )

    @cached_quantity
    def hod(self):
        """A class representing the HOD."""
        return self.hod_model(
            cosmo=self.cosmo,
            cm_relation=self.tracer_concentration,
            profile=self.tracer_profile,
            mdef=self.mdef,
            **self.hod_params,
        )

    # ===========================================================================
    # Basic HOD Quantities
    # ===========================================================================
    @cached_quantity
    def total_occupation(self):
        """The mean total occupation of the tracer as a function of halo mass."""
        return self.hod.total_occupation(self.m)

    @cached_quantity
    def satellite_occupation(self):
        """The mean satellite occupation of the tracer as a function of halo mass."""
        return self.hod.satellite_occupation(self.m)

    @cached_quantity
    def central_occupation(self):
        """The mean central occupation of the tracer as a function of halo mass."""
        return self.hod.central_occupation(self.m)

    @property
    def _central_occupation(self):
        """The central occupation to use when integrating over mass.

        The reason is because if a sharp cut happens, we need to make sure the spline
        carries all the way through past the mmin as unity. Setting the pixel below mmin
        to zero causes a bad spline.
        """
        return (
            np.ones_like(self.m)
            if (self.hod.sharp_cut and (self.hod._central or self.hod.central_condition_inherent))
            else self.central_occupation
        )

    @property
    def _total_occupation(self):
        """The total occupation to use when integrating over mass.

        See _central_occupation for why.
        """
        return self._central_occupation + self.satellite_occupation

    @cached_quantity
    def tracer_mmin(self):
        """The minimum halo mass of integrals over the tracer population.

        This is a little tricky, because HOD's which don't enforce the central condition,
        even if they have a sharp cut at mmin, should not stop the integral at the
        central's Mmin, but should rather continue to pick up the satellites in lower
        mass haloes. In that case this is ``None``, i.e. no lower limit is imposed.
        """
        if self.hod.sharp_cut and (self.hod._central or self.hod.central_condition_inherent):
            return 10**self.hod.mmin
        else:
            return None

    # ===========================================================================
    # Derived HOD Quantities
    # ===========================================================================
    @cached_quantity
    def mean_tracer_den(self):
        """
        The mean density of the tracer.

        This is always the *integrated* density. If `tracer_density` is supplied to the
        constructor, that value can be found as :meth:`.tracer_density`. It should be
        very close to this value.
        """
        return tools.spline_integral(
            self.m, self.dndm * self._total_occupation, xmin=self.tracer_mmin
        )

    @cached_quantity
    def mean_tracer_den_unit(self):
        """The mean density of the tracer, in the units defined in the HOD."""
        return self.mean_tracer_den * self.hod.unit_conversion(self.cosmo, self.z)

    @cached_quantity
    def bias_effective_tracer(self):
        """The tracer occupation-weighted halo bias factor (Tinker 2005)."""
        # Integrand is just the density of galaxies at mass m by bias
        b = tools.spline_integral(
            self.m,
            self.dndm * self._total_occupation * self.halo_bias,
            xmin=self.tracer_mmin,
        )
        return b / self.mean_tracer_den

    @cached_quantity
    def mass_effective(self):
        """Average host-halo mass (in log10 units)."""
        # Integrand is just the density of galaxies at mass m by m
        m = tools.spline_integral(
            self.m, self.m * self.dndm * self._total_occupation, xmin=self.tracer_mmin
        )

        return np.log10(m / self.mean_tracer_den)

    @cached_quantity
    def satellite_fraction(self):
        """The total fraction of tracers that are satellites.

        Note: this may not exist for every kind of tracer.
        """
        # Integrand is just the density of satellite galaxies at mass m
        s = tools.spline_integral(
            self.m, self.dndm * self.satellite_occupation, xmin=self.tracer_mmin
        )
        return s / self.mean_tracer_den

    @cached_quantity
    def central_fraction(self):
        """The total fraction of tracers that are centrals.

        Note: This may not exist for every kind of tracer.
        """
        return 1 - self.satellite_fraction

    @cached_quantity
    def tracer_density_m(self):
        """The total tracer density in halos of mass m."""
        return self.dndm * self.total_occupation

    # ===========================================================================
    # Tracer Profile cached quantities
    # ===========================================================================
    @cached_quantity
    def tracer_profile_ukm(self):
        """The mass-normalised fourier density profile of the tracer, shape (len(k), len(m))."""
        return self.tracer_profile.u(self.k, self.m, c=self.tracer_cmz_relation)

    @cached_quantity
    def tracer_profile_rho(self):
        """The mass-normalised density profile of the tracer, with shape (len(r), len(m))."""
        return self.tracer_profile.rho(self._r_table, self.m, norm="m", c=self.tracer_cmz_relation)

    @cached_quantity
    def tracer_profile_lam(self):
        """The mass-normalised profile self-convolution of the tracer, shape (len(r), len(m))."""
        if self.tracer_profile.has_lam:
            return self.tracer_profile.lam(self._r_table, self.m, c=self.tracer_cmz_relation)
        else:
            return None

    # ===========================================================================
    # 2-point tracer-tracer (HOD) statistics
    # ===========================================================================

    @cached_quantity
    def power_1h_ss_auto_tracer_fnc(self):
        """A callable returning the satellite-satellite part of
        the 1-halo term of the tracer auto-power spectrum.

        Note: May not exist for every kind of tracer.
        """
        p = self._do_1halo_integral(
            max_mmin=self.hod.mmin,
            integrand=self.tracer_profile_ukm**2 * self.dndm * self.hod.ss_pairs(self.m),
            mean_dens=self.mean_tracer_den,
        )

        return tools.ExtendedSpline(
            self.k,
            p,
            lower_func=tools._zero if self.force_1halo_turnover else "boundary",
            upper_func="power_law",
        )

    @cached_quantity
    def power_1h_ss_auto_tracer(self):
        """The satellite-satellite part of the 1-halo term of the tracer auto-power spectrum.

        Note: May not exist for every kind of tracer.
        """
        return self.power_1h_ss_auto_tracer_fnc(self.k_hm)

    @cached_quantity
    def corr_1h_ss_auto_tracer_fnc(self):
        """
        A callable returning the satellite-satellite part of
        the 1-halo term of the tracer auto-correlation function.

        Note: May not exist for every kind of tracer.
        """
        ss_pairs = self.hod.ss_pairs(self.m)
        if self.tracer_profile.has_lam:
            c = np.zeros_like(self._r_table)
            for i, lam in enumerate(self.tracer_profile_lam):
                c[i] = tools.spline_integral(
                    self.m, lam * self.dndm * ss_pairs, xmin=self.tracer_mmin
                )
            c = c / self.mean_tracer_den**2 - 1

        else:
            c = tools.hankel_transform(self.power_1h_ss_auto_tracer_fnc, self._r_table, "r")
        return tools.ExtendedSpline(
            self._r_table, c, lower_func="power_law", upper_func=tools._zero
        )

    @cached_quantity
    def corr_1h_ss_auto_tracer(self):
        """
        The satellite-satellite part of the 1-halo term of the tracer auto-correlation function.

        Note: May not exist for every kind of tracer.
        """
        return self.corr_1h_ss_auto_tracer_fnc(self.r)

    @cached_quantity
    def power_1h_cs_auto_tracer_fnc(self):
        """
        A callable returning the cen-sat part of
        the 1-halo term of the tracer auto-power spectrum.

        Note: May not exist for every kind of tracer.
        """
        p = self._do_1halo_integral(
            max_mmin=self.hod.mmin,
            integrand=self.dndm * 2 * self.hod.cs_pairs(self.m) * self.tracer_profile_ukm,
            mean_dens=self.mean_tracer_den,
        )

        return tools.ExtendedSpline(
            self.k,
            p,
            lower_func=tools._zero if self.force_1halo_turnover else "boundary",
            upper_func="power_law" if np.all(p[-10:] > 0) else tools._zero,
        )

    @cached_quantity
    def power_1h_cs_auto_tracer(self):
        """The cen-sat part of the 1-halo term of the tracer auto-power spectrum.

        Note: May not exist for every kind of tracer.
        """
        return self.power_1h_cs_auto_tracer_fnc(self.k_hm)

    @cached_quantity
    def corr_1h_cs_auto_tracer_fnc(self):
        """A callable returning the cen-sat part of
        the 1-halo term of the tracer auto-correlation function.

        Note: May not exist for every kind of tracer.
        """
        c = np.zeros_like(self._r_table)
        cs_pairs = self.hod.cs_pairs(self.m)
        for i, rho in enumerate(self.tracer_profile_rho):
            c[i] = tools.spline_integral(
                self.m, self.dndm * 2 * cs_pairs * rho, xmin=self.tracer_mmin
            )

        c = c / self.mean_tracer_den**2 - 1

        return tools.ExtendedSpline(
            self._r_table, c, lower_func="power_law", upper_func=tools._zero
        )

    @cached_quantity
    def corr_1h_cs_auto_tracer(self):
        """The cen-sat part of the 1-halo term of the tracer auto-correlation function.

        Note: May not exist for every kind of tracer.
        """
        return self.corr_1h_cs_auto_tracer_fnc(self.r)

    @cached_quantity
    def power_1h_auto_tracer_fnc(self):
        """A callable returning the total 1-halo term of the tracer auto power spectrum."""
        return tools._SumCallable(
            self.power_1h_cs_auto_tracer_fnc, self.power_1h_ss_auto_tracer_fnc
        )

    @cached_quantity
    def power_1h_auto_tracer(self):
        """The total 1-halo term of the tracer auto power spectrum."""
        return self.power_1h_auto_tracer_fnc(self.k_hm)

    @cached_quantity
    def corr_1h_auto_tracer_fnc(self):
        """A callable returning the 1-halo term of the tracer auto correlations."""
        if self.tracer_profile.has_lam:
            c = np.zeros_like(self._r_table)

            ss_pairs = self.hod.ss_pairs(self.m)
            cs_pairs = self.hod.cs_pairs(self.m)
            for i, (rho, lam) in enumerate(zip(self.tracer_profile_rho, self.tracer_profile_lam)):
                c[i] = tools.spline_integral(
                    self.m,
                    self.dndm
                    * (ss_pairs * lam + 2 * cs_pairs * rho)
                    * (self._central_occupation if self.hod._central else 1),
                    xmin=self.tracer_mmin,
                )

            c /= self.mean_tracer_den**2

        else:
            try:
                return tools._SumCallable(
                    self.corr_1h_cs_auto_tracer_fnc,
                    self.corr_1h_ss_auto_tracer_fnc,
                    offset=1,
                )
            except AttributeError:
                c = tools.hankel_transform(self.power_1h_auto_tracer_fnc, self.r, "r")

        return tools.ExtendedSpline(
            self._r_table, c, lower_func="power_law", upper_func=tools._zero
        )

    @cached_quantity
    def corr_1h_auto_tracer(self):
        """The 1-halo term of the tracer auto correlations."""
        return self.corr_1h_auto_tracer_fnc(self.r)

    @cached_quantity
    def _tracer_exclusion(self):
        # Use _total_occupation (which is 1.0 for centrals below mmin for sharp-cut HODs)
        # so that the integrand is smooth across the lower-mass boundary. The actual
        # lower bound is enforced via xmin=self.tracer_mmin in the spline integration,
        # giving a smoothly varying 2-halo term as Mmin is changed.
        densityfunc = self.dndm * self._total_occupation / self.mean_tracer_den

        if self.sd_bias_model is not None:
            bias = np.outer(self.sd_bias_correction, self.halo_bias)
        else:
            bias = self.halo_bias

        return self.exclusion_model(
            m=self.m,
            density=densityfunc,
            power_integrand=densityfunc * self.tracer_profile_ukm,
            bias=bias,
            r=self._r_table,
            halo_density=self.halo_overdensity_mean * self.mean_density0,
            xmin=self.tracer_mmin,
            **self.exclusion_params,
        )

    @cached_quantity
    def power_2h_auto_tracer_fnc(self):
        """Return the 2-halo term of the tracer auto-power spectrum at k."""
        return self._get_power_2h_auto_fnc(
            self._tracer_exclusion,
            self.bias_effective_tracer,
            debias=False,
        )

    @cached_quantity
    def power_2h_auto_tracer(self):
        """The 2-halo term of the tracer auto-power spectrum."""
        return self.power_2h_auto_tracer_fnc(self.k_hm)

    @cached_quantity
    def corr_2h_auto_tracer_fnc(self):
        """A callable returning the 2-halo term of the tracer auto-correlation."""
        return self._get_corr_2h_auto_fnc(
            self._tracer_exclusion, self.bias_effective_tracer, debias=False
        )

    @cached_quantity
    def corr_2h_auto_tracer(self):
        """The 2-halo term of the tracer auto-correlation."""
        return self.corr_2h_auto_tracer_fnc(self.r)

    @cached_quantity
    def power_auto_tracer_fnc(self):
        """A callable returning the tracer auto-power spectrum."""
        # Bind the component callables now (rather than via a lambda over ``self``) so
        # that the dependency tracking of this cached quantity sees them.
        return tools._SumCallable(self.power_1h_auto_tracer_fnc, self.power_2h_auto_tracer_fnc)

    @cached_quantity
    def power_auto_tracer(self):
        """Auto-power spectrum of the tracer."""
        return self.power_auto_tracer_fnc(self.k_hm)

    @cached_quantity
    def corr_auto_tracer_fnc(self):
        """A callable returning the tracer auto correlation function."""
        return tools._SumCallable(self.corr_1h_auto_tracer_fnc, self.corr_2h_auto_tracer_fnc)

    @cached_quantity
    def corr_auto_tracer(self):
        """The tracer auto correlation function."""
        return self.corr_auto_tracer_fnc(self.r)

    # ===========================================================================
    # Cross-correlations
    # ===========================================================================
    @cached_quantity
    def power_1h_cross_tracer_matter_fnc(self):
        """
        A callable returning the total 1-halo cross-power spectrum
        between tracer and matter.
        """
        p = np.zeros_like(self.k)
        for i, (ut, uh) in enumerate(zip(self.tracer_profile_ukm, self.halo_profile_ukm)):
            p[i] = tools.spline_integral(
                self.m,
                self.dndm
                * self.m
                * uh
                * (self._central_occupation + self.satellite_occupation * ut),
                xmin=self.tracer_mmin,
            )

        p /= self.mean_tracer_den * self.mean_density0
        return tools.ExtendedSpline(self.k, p, lower_func="power_law", upper_func="power_law")

    @cached_quantity
    def power_1h_cross_tracer_matter(self):
        """The total 1-halo cross-power spectrum between tracer and matter."""
        return self.power_1h_cross_tracer_matter_fnc(self.k_hm)

    @cached_quantity
    def corr_1h_cross_tracer_matter_fnc(self):
        """A callable returning the 1-halo cross-corr between tracer and matter."""
        corr = tools.hankel_transform(self.power_1h_cross_tracer_matter_fnc, self._r_table, "r")
        return tools.ExtendedSpline(
            self._r_table, corr, lower_func="power_law", upper_func=tools._zero
        )

    @cached_quantity
    def corr_1h_cross_tracer_matter(self):
        """The 1-halo term of the cross correlation between tracer and matter."""
        return self.corr_1h_cross_tracer_matter_fnc(self.r)

    @cached_quantity
    def power_2h_cross_tracer_matter_fnc(self):
        """A callable returning the 2-halo cross-power between tracer and matter."""
        # Do this the simple way for now
        bt = np.zeros_like(self.k)
        bm = np.zeros_like(self.k)
        for i, (ut, um) in enumerate(zip(self.tracer_profile_ukm, self.halo_profile_ukm)):
            bt[i] = tools.spline_integral(
                self.m,
                self.dndm
                * self.halo_bias
                * (self._central_occupation + self.satellite_occupation * ut),
                xmin=self.tracer_mmin,
            )
            bm[i] = tools.spline_integral(self.m, self.dndm * self.halo_bias * self.m * um)

        power = (
            bt
            * bm
            * self._power_halo_centres_fnc(self.k)
            / (self.mean_tracer_den * self.mean_density0)
        )

        return tools.ExtendedSpline(
            self.k,
            power,
            lower_func="power_law",
            upper_func="power_law" if "filtered" not in self.hc_spectrum else tools._zero,
        )

    @cached_quantity
    def power_2h_cross_tracer_matter(self):
        """The 2-halo term of the cross-power spectrum between tracer and matter."""
        return self.power_2h_cross_tracer_matter_fnc(self.k_hm)

    @cached_quantity
    def corr_2h_cross_tracer_matter_fnc(self):
        """A callable returning the 2-halo cross-corr between tracer and matter."""
        corr = tools.hankel_transform(self.power_2h_cross_tracer_matter_fnc, self._r_table, "r")
        return tools.ExtendedSpline(
            self._r_table, corr, lower_func="power_law", upper_func=tools._zero
        )

    @cached_quantity
    def corr_2h_cross_tracer_matter(self):
        """The 2-halo term of the cross-correlation between tracer and matter."""
        return self.corr_2h_cross_tracer_matter_fnc(self.r)

    @cached_quantity
    def power_cross_tracer_matter_fnc(self):
        """A callable returning cross-power spectrum of tracer and matter."""
        return tools._SumCallable(
            self.power_1h_cross_tracer_matter_fnc, self.power_2h_cross_tracer_matter_fnc
        )

    @cached_quantity
    def power_cross_tracer_matter(self):
        """Cross-power spectrum between tracer and matter."""
        return self.power_cross_tracer_matter_fnc(self.k_hm)

    @cached_quantity
    def corr_cross_tracer_matter_fnc(self):
        """A callable returning the cross-correlation of tracer with matter."""
        return tools._SumCallable(
            self.corr_1h_cross_tracer_matter_fnc,
            self.corr_2h_cross_tracer_matter_fnc,
            offset=1,
        )

    @cached_quantity
    def corr_cross_tracer_matter(self):
        """Cross-correlation of tracer with matter."""
        return self.corr_cross_tracer_matter_fnc(self.r)

    # ===========================================================================
    # Other utilities
    # ===========================================================================
    def _find_m_min(self, ng: float) -> float:
        """
        Calculate the ``M_min`` of the HOD that yields a given mean tracer density.

        Parameters
        ----------
        ng : float
            The desired mean density of the tracer, i.e. of :attr:`mean_tracer_den`.

        Returns
        -------
        float
            The log10 of the minimum halo mass.

        Raises
        ------
        ValueError
            If the density is not positive.
        NGException
            If no ``M_min`` in the mass range of the model gives this density.
        """
        if not ng > 0:
            raise ValueError(f"tracer_density must be positive, got {ng}.")

        _ = self.power  # This just makes sure the power is gotten and copied
        c = self.clone(hod_params={"M_min": self.Mmin}, dlog10m=0.01)

        def ln_density_ratio(mmin: float) -> float:
            c.update(hod_params={"M_min": mmin})
            # The integral of a vanishing density can be zero or slightly negative.
            return np.log(max(c.mean_tracer_den, np.finfo(float).tiny) / ng)

        # The density does not increase with M_min. Leave a few masses above the upper
        # limit, since the HOD must not mask out all of them.
        lo, hi = self.Mmin, np.log10(c.m[-5])
        ratio_lo, ratio_hi = ln_density_ratio(lo), ln_density_ratio(hi)

        if ratio_lo < 0:
            raise NGException(
                f"Maximum mean galaxy density exceeded. User input required density of {ng}, "
                f"but maximum density (with HOD M_min == DM Mmin) is {ng * np.exp(ratio_lo)}. "
                "Consider decreasing Mmin, or checking tracer_density."
            )
        if ratio_hi > 0:
            raise NGException(
                f"User input required density of {ng}, but the density does not go below "
                f"{ng * np.exp(ratio_hi)} for any M_min up to Mmax. If satellites also occupy "
                "haloes below M_min, consider requiring a central in haloes with satellites "
                "(hod_params={'central': True}) or changing the satellite parameters. Otherwise, "
                "consider increasing Mmax, or a HOD whose density depends on M_min."
            )

        return brentq(ln_density_ratio, lo, hi, xtol=1e-6)


# For compatibility
HaloModel = TracerHaloModel


class NGException(Exception):
    """Exception raised when mean tracer density errors in computation."""
