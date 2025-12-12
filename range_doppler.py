# ===========================================================================
# Copyright (C) 2022 Infineon Technologies AG
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
# ===========================================================================

import argparse
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

from ifxradarsdk import get_version_full
from ifxradarsdk.fmcw import DeviceFmcw
from ifxradarsdk.fmcw.types import FmcwSimpleSequenceConfig, FmcwMetrics
from helpers.DopplerAlgo import *


# -------------------------------------------------
# Presentation
# -------------------------------------------------
class Draw:
    # Represents drawing for example: one subplot per antenna.

    def __init__(self, max_speed_m_s, max_range_m, num_ant):
        # max_range_m:   maximum supported range
        # max_speed_m_s: maximum supported speed
        # num_ant:       number of available antennas
        self._h = []
        self._max_speed_m_s = max_speed_m_s
        self._max_range_m = max_range_m
        self._num_ant = num_ant

        plt.ion()

        self._fig, ax = plt.subplots(
            nrows=1,
            ncols=num_ant,
            figsize=((num_ant + 1) // 2, 2)
        )

        # Normalize ax to always be a list for easy iteration
        if num_ant == 1:
            self._ax = [ax]
        else:
            self._ax = list(ax)

        self._fig.canvas.manager.set_window_title("Doppler")
        self._fig.set_size_inches(3 * num_ant + 1, 3 + 1 / num_ant)
        self._fig.canvas.mpl_connect('close_event', self.close)
        self._is_window_open = True

        self._colorbar = None

    def _draw_first_time(self, data_all_antennas):
        # First time draw.
        # It computes global min/max and draws all antennas in same scale.

        minmin = min([np.min(data) for data in data_all_antennas])
        maxmax = max([np.max(data) for data in data_all_antennas])

        for i_ant in range(self._num_ant):
            data = data_all_antennas[i_ant]
            h = self._ax[i_ant].imshow(
                data,
                vmin=minmin,
                vmax=maxmax,
                cmap='hot',
                extent=(
                    -self._max_speed_m_s,   # x: velocity
                    self._max_speed_m_s,
                    0,                      # y: distance
                    self._max_range_m
                ),
                origin='lower'
            )
            self._h.append(h)

            # Axis labels and titles are useful for live viewing;
            # they will be stripped out when saving images for ML.
            self._ax[i_ant].set_xlabel("velocity (m/s)")
            self._ax[i_ant].set_ylabel("distance (m)")
            self._ax[i_ant].set_title("antenna #" + str(i_ant))

        self._fig.subplots_adjust(right=0.8)
        cbar_ax = self._fig.add_axes([0.85, 0.0, 0.03, 1])
        self._colorbar = self._fig.colorbar(self._h[0], cax=cbar_ax)
        self._colorbar.ax.set_ylabel("magnitude (dB)")

    def _draw_next_time(self, data_all_antennas):
        # Update existing images with new data.
        for i_ant in range(self._num_ant):
            data = data_all_antennas[i_ant]
            self._h[i_ant].set_data(data)

    def draw(self, data_all_antennas):
        # Draw plots for all antennas (live update).
        if self._is_window_open:
            if len(self._h) == 0:  # first run
                self._draw_first_time(data_all_antennas)
            else:
                self._draw_next_time(data_all_antennas)

            self._fig.canvas.draw_idle()
            self._fig.canvas.flush_events()

    def save(self, path: Path):
        """
        Save the current figure (all antennas) to an image file,
        with no axes, ticks, labels, titles, or colorbar.
        This produces a clean "raw" plot for ML training.
        """
        # Turn off axis labels, ticks, and frames
        for ax in self._ax:
            ax.set_axis_off()

        # Remove colorbar if present
        if self._colorbar is not None:
            self._colorbar.remove()
            self._colorbar = None

        # Save tight, no padding around the image
        self._fig.savefig(
            path,
            dpi=150,
            bbox_inches="tight",
            pad_inches=0
        )

        print(f"Saved {path}")

    def close(self, event=None):
        if self.is_open():
            self._is_window_open = False
            plt.close(self._fig)
            plt.close('all')  # Needed for some Matplotlib versions
            print('Application closed!')

    def is_open(self):
        return self._is_window_open


# -------------------------------------------------
# Helpers
# -------------------------------------------------
def parse_program_arguments(description, def_nframes, def_frate):
    # Parse all program attributes.
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument(
        '-n', '--nframes',
        type=int,
        default=def_nframes,
        help="number of frames, default " + str(def_nframes)
    )
    parser.add_argument(
        '-f', '--frate',
        type=int,
        default=def_frate,
        help="frame rate in Hz, default " + str(def_frate)
    )

    # Data-collection options
    parser.add_argument(
        '--label',
        type=str,
        choices=['resting', 'pushing'],
        help=(
            "If set, run in data-collection mode and label samples as this "
            "gesture (e.g. 'resting' or 'pushing')."
        )
    )

    parser.add_argument(
        '--num_samples',
        type=int,
        default=None,
        help="Number of labeled samples to capture when --label is set."
    )

    parser.add_argument(
        '--out_dir',
        type=str,
        default='data',
        help="Base output directory for saved images (default: 'data')."
    )

    return parser.parse_args()


def linear_to_dB(x):
    return 20 * np.log10(abs(x))


# -------------------------------------------------
# Main logic
# -------------------------------------------------
if __name__ == '__main__':
    args = parse_program_arguments(
        '''Displays range doppler map from Radar Data''',
        def_nframes=50,
        def_frate=5
    )

    with DeviceFmcw() as device:
        print(f"Radar SDK Version: {get_version_full()}")
        print("Sensor: " + str(device.get_sensor_type()))

        # use all available antennas
        num_rx_antennas = device.get_sensor_information()["num_rx_antennas"]

        metrics = FmcwMetrics(
            range_resolution_m=0.15,
            max_range_m=4.8,
            max_speed_m_s=2.45,
            speed_resolution_m_s=0.2,
            center_frequency_Hz=60_750_000_000,
        )

        # create acquisition sequence based on metrics parameters
        sequence = device.create_simple_sequence(FmcwSimpleSequenceConfig())
        sequence.loop.repetition_time_s = 1 / args.frate  # set frame repetition time

        # convert metrics into chirp loop parameters
        chirp_loop = sequence.loop.sub_sequence.contents
        device.sequence_from_metrics(metrics, chirp_loop)

        # set remaining chirp parameters which are not derived from metrics
        chirp = chirp_loop.loop.sub_sequence.contents.chirp
        chirp.sample_rate_Hz = 1_000_000
        chirp.rx_mask = (1 << num_rx_antennas) - 1
        chirp.tx_mask = 1
        chirp.tx_power_level = 31
        chirp.if_gain_dB = 33
        chirp.lp_cutoff_Hz = 500000
        chirp.hp_cutoff_Hz = 80000

        device.set_acquisition_sequence(sequence)

        doppler = DopplerAlgo(
            chirp.num_samples,
            chirp_loop.loop.num_repetitions,
            num_rx_antennas
        )
        draw = Draw(
            metrics.max_speed_m_s,
            metrics.max_range_m,
            num_rx_antennas
        )

        # -------------------------------------------------
        # Mode 1: Data collection (label provided)
        # -------------------------------------------------
        if args.label is not None:
            out_dir = Path(args.out_dir) / args.label
            out_dir.mkdir(parents=True, exist_ok=True)
            num_samples = args.num_samples if args.num_samples is not None else args.nframes

            print("\n[Data collection mode]")
            print(f"Label        : {args.label}")
            print(f"Num samples  : {num_samples}")
            print(f"Output folder: {out_dir.resolve()}")

            # Small delay so you can get into position
            print("\nGet into position for this gesture, starting capture in 3 seconds...")
            time.sleep(3)

            for i in range(num_samples):
                if not draw.is_open():
                    print("Window closed by user, stopping data collection.")
                    break

                print(f"Capturing sample {i+1}/{num_samples} ({args.label})")

                frame_contents = device.get_next_frame()
                frame_data = frame_contents[0]
                data_all_antennas = []

                for i_ant in range(num_rx_antennas):  # for each antenna
                    mat = frame_data[i_ant, :, :]
                    dfft_dbfs = linear_to_dB(doppler.compute_doppler_map(mat, i_ant))
                    data_all_antennas.append(dfft_dbfs)

                # update plot and save as image (axis-free)
                draw.draw(data_all_antennas)
                filename = out_dir / f"{args.label}_{i:03d}.png"
                draw.save(filename)

            draw.close()

        # -------------------------------------------------
        # Mode 2: Original live viewer (no label)
        # -------------------------------------------------
        else:
            for frame_number in range(args.nframes):  # for each frame
                if not draw.is_open():
                    break

                frame_contents = device.get_next_frame()
                frame_data = frame_contents[0]
                data_all_antennas = []

                for i_ant in range(num_rx_antennas):  # for each antenna
                    mat = frame_data[i_ant, :, :]
                    dfft_dbfs = linear_to_dB(doppler.compute_doppler_map(mat, i_ant))
                    data_all_antennas.append(dfft_dbfs)

                draw.draw(data_all_antennas)

            draw.close()
