# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
import sys
from dataclasses import dataclass

import fastf1 as ff1
import numpy as np
import pandas as pd

# Add parent directories to path to find utils module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))
from utils.logging_config import get_logger  # NOQA

logger = get_logger(__name__)


@dataclass
class DriverData:
    lap_no: np.ndarray
    position: np.ndarray
    lap_time: np.ndarray
    pit_time: np.ndarray
    delta_lap_time: np.ndarray
    delta_to_lead: np.ndarray


@dataclass
class OptimizationData:
    safety_car: np.ndarray
    lap_no: np.ndarray
    position: np.ndarray
    lap_time: np.ndarray
    pit_time: np.ndarray
    delta_lap_time: np.ndarray
    delta_to_lead: np.ndarray


class F1data:
    def __init__(self, year, race, remove_dnf=False, cumulative_dtl=True):
        self.year = year
        self.race = race
        self.remove_dnf = remove_dnf
        self.cumulative_dtl = cumulative_dtl
        self._get_race_info()

    def _get_race_info(self):
        self.session = ff1.get_session(self.year, self.race, "R")  # R is for Race
        self.session.load(telemetry=False, weather=True, laps=True, messages=True)

        self.total_laps = self.session.total_laps

        safety_status = self.session.laps.pick_track_status("24", "any")["LapNumber"].unique()
        safety_car = -1 * np.ones(self.total_laps)
        for lap in safety_status:
            safety_car[int(lap) - 1] = 1
        self.safety_car = safety_car

    def _get_driver_info(self, driver, d, remove_dnf):
        driver_laps = self.session.laps.pick_drivers(driver)
        raw_lap_nos = driver_laps["LapNumber"].to_numpy()
        laps_ran = (raw_lap_nos + 1) / (self.total_laps + 1)

        positions = driver_laps["Position"].to_numpy()
        positions = np.array([p if not np.isnan(p) else d + 1 for p in positions])

        # https://github.com/theOehrly/Fast-F1/discussions/762#discussioncomment-13683485
        # says that all lap times greater than 150seconds is pd.NaT, I'm just fixing NaTs to 150
        lap_times = driver_laps["LapTime"].dt.total_seconds().to_numpy()
        lap_times = [
            lap_times[i].item() if not np.isnan(lap_times[i]) else 150
            for i in range(len(lap_times))
        ]

        dtl_data = [lap_times, positions]

        if laps_ran.shape[0] == 0:
            logger.info(
                f'Driver {driver_laps["Driver"].iloc[0]} did not start in {self.race} Grand Prix {self.year}.'
            )
            return None, dtl_data
        elif len(laps_ran) < self.total_laps - 1:
            logger.info(
                f'Driver {driver_laps["Driver"].iloc[0]} did not finish in {self.race} Grand Prix {self.year}, ran {laps_ran.shape[0]} laps.'
            )
            if remove_dnf:
                return None, dtl_data

        pit_times = self._get_pit_times(
            driver_laps["PitInTime"], driver_laps["PitOutTime"], laps_ran
        )
        corrected_lap_times = self._get_corrected_lap_times(lap_times, pit_times, raw_lap_nos)
        delta_lap = self._get_delta_lap_times(corrected_lap_times, laps_ran)

        d_data = DriverData(
            lap_no=laps_ran,
            position=positions,
            lap_time=corrected_lap_times,
            pit_time=pit_times,
            delta_lap_time=delta_lap,
            delta_to_lead=None,
        )

        return d_data, dtl_data

    def _get_delta_lap_times(self, lap_times, lap_no):
        rolling_window = 11
        delta_lap = np.zeros(len(lap_no))
        for ll in range(2, len(lap_no)):
            if ll < rolling_window:
                k = ll - 1
            else:
                k = rolling_window - 1
            delta_lap[ll] = np.mean(lap_times[ll - k : ll] - lap_times[ll - k - 1 : ll - 1])
        return delta_lap

    def _get_corrected_lap_times(self, lap_times, pit_times, lap_no):
        mass_full = 100
        b_fuel = 1.79
        mass2laptime = 0.033
        fuel_corrected_lap_times = lap_times - (mass_full - b_fuel * (lap_no - 1)) * mass2laptime

        pit_effects = np.zeros(len(lap_no))
        for i in range(len(lap_no)):
            if pit_times[i] > 0:
                pit_effects[i - 1] = 0.17 * pit_times[i]
                pit_effects[i] = 0.83 * pit_times[i]

        return fuel_corrected_lap_times - pit_effects

    def _get_pit_times(self, pitins, pitouts, laps_ran):
        pitin_times = np.zeros(len(laps_ran))
        pitout_times = np.zeros(len(laps_ran))
        for ll in range(len(laps_ran)):
            try:
                if not (pitins.iloc[ll] is pd.NaT and pitouts.iloc[ll + 1] is pd.NaT):
                    pitin_times[ll + 1] = pitins.dt.total_seconds().iloc[ll]
                    pitout_times[ll + 1] = pitouts.dt.total_seconds().iloc[ll + 1]
            except Exception:
                break

        pit_times = pitout_times - pitin_times
        return pit_times

    def get_data(self):
        self.data = {}
        dtl_all = []
        for d, driver in enumerate(self.session.drivers):
            driver_data, dtl_data = self._get_driver_info(driver, d, remove_dnf=self.remove_dnf)
            dtl_all.append(dtl_data)
            if driver_data is None:
                continue
            else:
                self.data[d] = driver_data

        if self.cumulative_dtl:
            delta_to_lead = self._get_delta_to_lead(dtl_all)
        else:
            delta_to_lead = self._get_delta_to_lead_legacy(dtl_all)
        for d in self.data.keys():
            self.data[d].delta_to_lead = delta_to_lead[d]

        # self._pad_data(self.data)
        self.to_numpy()
        self._normalize_data()

        preferences = [
            [i, j, 0] for i in range(len(self.data) - 1) for j in range(i + 1, len(self.data))
        ]
        return self.data, preferences

    def _get_delta_to_lead(self, data):
        """Cumulative time gap (seconds) to the car directly ahead.

        Accumulates per-lap time differences: gap increases when this driver
        is slower than the car ahead, decreases when faster. P1 has gap = 0.
        Small gap = close to car ahead = high robustness under Always(gap <= ub).
        """
        delta_to_lead = []
        for driver in data:
            gap = np.zeros(len(driver[0]))
            for ll in range(len(driver[0])):
                if driver[1][ll] == 1:
                    gap[ll] = 0.0
                else:
                    prev_gap = gap[ll - 1] if ll > 0 else 0.0
                    ahead_lap_time = None
                    for i in range(len(data)):
                        if len(data[i][1]) > ll and data[i][1][ll] == driver[1][ll] - 1:
                            ahead_lap_time = data[i][0][ll]
                            break
                    if ahead_lap_time is not None:
                        gap[ll] = prev_gap + (driver[0][ll] - ahead_lap_time)
                    else:
                        gap[ll] = prev_gap
            delta_to_lead.append(gap)

        return delta_to_lead

    def _get_delta_to_lead_legacy(self, data):
        """Original per-lap time difference to the car directly ahead.
        P1 sentinel = -2. Positive = this driver faster (gaining), negative = losing.
        Note: semantically inverted under Always(dtl <= ub) — kept for comparison.
        """
        delta_to_lead = []
        idx = 0
        for driver in data:
            dtl = np.zeros(len(driver[0]))
            for ll in range(len(driver[0])):
                if driver[1][ll] != 1:
                    for i in range(len(data)):
                        if len(data[i][1]) > ll and data[i][1][ll] == driver[1][ll] - 1:
                            idx = i
                            break
                    dtl[ll] = data[idx][0][ll] - driver[0][ll]
                else:
                    dtl[ll] = -2
            delta_to_lead.append(dtl)
        return delta_to_lead

    def _pad_data(self, data):
        padded_data = np.zeros((len(data.keys()), self.total_laps, 7))
        for d in data.keys():
            fill_length = self.total_laps - len(data[d].lap_no)
            laps_ran = np.pad(data[d].lap_no, (0, fill_length), constant_values=data[d].lap_no[-1])
            position = np.pad(
                data[d].position, (0, fill_length), constant_values=data[d].position[-1]
            )
            corr_lap_times = np.pad(
                data[d].lap_time, (0, fill_length), constant_values=data[d].lap_time[-1]
            )
            pit_times = np.pad(data[d].pit_time, (0, fill_length), constant_values=0)
            delta_lap = np.pad(
                data[d].delta_lap_time,
                (0, fill_length),
                constant_values=data[d].delta_lap_time[-1],
            )
            delta_to_lead = np.pad(
                data[d].delta_to_lead, (0, fill_length), constant_values=data[d].delta_to_lead[-1]
            )

            padded_data[d, :, :] = np.column_stack(
                (
                    self.safety_car,
                    laps_ran,
                    position,
                    corr_lap_times,
                    pit_times,
                    delta_lap,
                    delta_to_lead,
                )
            )

        return np.array(padded_data)

    def to_numpy(self):
        self.data = self._pad_data(self.data)
        if self.data.ndim < 2:
            self.data = self.data[np.newaxis, ...]

    def _normalize_data(self):
        for i in [2, 3, 4, 5, 6]:
            self.data[:, :, i] = (self.data[:, :, i] - np.min(self.data[:, :, i])) / (
                np.max(self.data[:, :, i]) - np.min(self.data[:, :, i])
            )


def get_training_data(year_list, race, remove_dnf=True, cumulative_dtl=True):
    training_data = None
    training_preferences = None
    for year in year_list:
        if training_data is None:
            f1data = F1data(year, race, remove_dnf, cumulative_dtl)
            training_data, training_preferences = f1data.get_data()
        else:
            f1data = F1data(year, race, remove_dnf, cumulative_dtl)
            race_data, preferences = f1data.get_data()
            training_preferences += [
                [training_data.shape[0] + i, training_data.shape[0] + j, 0]
                for i in range(len(race_data))
                for j in range(i + 1, len(race_data))
            ]
            training_data = np.concatenate((training_data, race_data), axis=0)

    t_data = OptimizationData(
        safety_car=training_data[:, :, 0],
        lap_no=training_data[:, :, 1],
        position=training_data[:, :, 2],
        lap_time=training_data[:, :, 3],
        pit_time=training_data[:, :, 4],
        delta_lap_time=training_data[:, :, 5],
        delta_to_lead=training_data[:, :, 6],
    )
    logger.info(
        f"Training data shape: {training_data.shape}, Number of preferences: {len(training_preferences)}"
    )

    return t_data, training_preferences


if __name__ == "__main__":
    years = [2021, 2022, 2024]
    race = "Monza"

    training_data, training_preferences = get_training_data(years, race)
