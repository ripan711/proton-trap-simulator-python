"""Physical constants and unit conversions used by the simulation."""

from __future__ import annotations

from dataclasses import dataclass

from scipy.constants import elementary_charge, physical_constants


@dataclass(frozen=True, slots=True)
class PhysicalConstants:
    """Numerical constants needed by the BL2 model.

    Mass-energy values are stored in eV so that a proton moving through one volt
    gains one electron-volt of potential energy numerically.
    """

    proton_mass_kg: float
    proton_charge_c: float
    neutron_mass_ev: float
    proton_mass_ev: float
    electron_mass_ev: float
    speed_of_light_m_s: float
    axial_vector_ratio: float = -1.2754

    @property
    def neutron_proton_delta_ev(self) -> float:
        return self.neutron_mass_ev - self.proton_mass_ev

    @property
    def neutron_proton_sum_ev(self) -> float:
        return self.neutron_mass_ev + self.proton_mass_ev

    @property
    def proton_recoil_endpoint_ev(self) -> float:
        """Maximum proton kinetic energy for neutron beta decay."""
        mn = self.neutron_mass_ev
        mp = self.proton_mass_ev
        me = self.electron_mass_ev
        proton_total_energy = (mn * mn + mp * mp - me * me) / (2.0 * mn)
        return proton_total_energy - mp


PHYSICAL_CONSTANTS = PhysicalConstants(
    proton_mass_kg=physical_constants["proton mass"][0],
    proton_charge_c=elementary_charge,
    neutron_mass_ev=physical_constants["neutron mass energy equivalent in MeV"][0] * 1e6,
    proton_mass_ev=physical_constants["proton mass energy equivalent in MeV"][0] * 1e6,
    electron_mass_ev=physical_constants["electron mass energy equivalent in MeV"][0] * 1e6,
    speed_of_light_m_s=physical_constants["speed of light in vacuum"][0],
)

MM_TO_M = 1e-3
M_TO_MM = 1e3
