import numpy as np
from typing import Literal, Union
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

class Visualizer:
    # @staticmethod
    # def plot_podosome_associated_signals(
    #     result,
    #     save_path: Union[str] = None,
    #     kind: Literal["hexbin", "kde", "kde_smooth"] = "hexbin",
    #     show: bool = True,
    #     save: bool = True,
    # ):

    #     signals = result.get_signals(podosome_associated=True, is_control=False)

    #     if not signals:
    #         print("No podosome-associated signals found.")
    #         return

    #     resolution_factor = 17.0
    #     dist = np.array([s.distance_to_podosome for s in signals]) / resolution_factor
    #     height = np.array([s.relative_signal_height for s in signals])

    #     df = pd.DataFrame({
    #         "DistToPodo": dist,
    #         "RelativeSignalHeight": height
    #     })

    #     params = {
    #         "hexbin": {"kind": "hex", "cmap": "Blues", "height": 8},
    #         "kde": {"kind": "kde", "fill": True, "cmap": "Blues", "height": 8},
    #         "kde_smooth": {"kind": "kde", "fill": True, "cmap": "Blues", "levels": 100, "height": 8},
    #     }.get(kind, {})

    #     sns.set_theme(style="white")
    #     plot = sns.jointplot(data=df, x="DistToPodo", y="RelativeSignalHeight", **params)

    #     ax_x, ax_y = plot.ax_marg_x, plot.ax_marg_y
    #     sns.histplot(dist, ax=ax_x, color="#104862", kde=False, alpha=0.6)
    #     sns.histplot(y=height, ax=ax_y, color="#104862", kde=False, alpha=0.6)

    #     std_x, std_y = np.std(dist), np.std(height)
    #     med_x, med_y = np.median(dist), np.median(height)

    #     ax_x.axvline(dist.mean() - std_x, color="black", linestyle="dashed", linewidth=1.2)
    #     ax_x.axvline(dist.mean() + std_x, color="black", linestyle="dashed", linewidth=1.2)
    #     ax_y.axhline(height.mean() - std_y, color="black", linestyle="dashed", linewidth=1.2)
    #     ax_y.axhline(height.mean() + std_y, color="black", linestyle="dashed", linewidth=1.2)

    #     ax_x.axvline(med_x, color="red", linewidth=1.5)
    #     ax_y.axhline(med_y, color="red", linewidth=1.5)

    #     ax_x.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    #     ax_y.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    #     plot.figure.suptitle("Spatial Relationship of PLA Signals and Podosomes", fontsize=16)
    #     plot.figure.subplots_adjust(top=0.95)
    #     plot.ax_joint.set_xlabel("Distance to Podosome [μm]")
    #     plot.ax_joint.set_ylabel("Relative Signal Height")
    #     plot.ax_joint.grid(False)

    #     plot.figure.text(
    #         0.8, 0.14, f"n = {len(dist)}", fontsize=12, ha='right', va='top',
    #         bbox=dict(facecolor='none', edgecolor='black', boxstyle='round,pad=0.5')
    #     )

    #     ax_x.text(
    #         0.05, 0.8, f"Std: {std_x:.2f}\nMedian: {med_x:.2f}", transform=ax_x.transAxes,
    #         fontsize=11, ha='left', va='top',
    #         bbox=dict(facecolor='none', edgecolor='black', boxstyle='round,pad=0.5')
    #     )

    #     ax_y.text(
    #         0.6, 0.98, f"Std: {std_y:.2f}\nMedian: {med_y:.2f}", transform=ax_y.transAxes,
    #         fontsize=11, ha='center', va='bottom',
    #         bbox=dict(facecolor='none', edgecolor='black', boxstyle='round,pad=0.5')
    #     )

    #     plot.ax_joint.axhline(y=1.0, color="dimgray", linestyle=(0, (3, 3)), linewidth=0.8, alpha=1.0)
    #     plot.ax_joint.text(
    #         x=plot.ax_joint.get_xlim()[1] * 0.8,
    #         y=1.02,
    #         s="Podosome Apex",
    #         fontsize=12, color="dimgray", fontweight="medium", alpha=1.0
    #     )

    #     if show:
    #         plt.show()

    #     if save and save_path:
    #         plot.savefig(str(save_path), dpi=300, bbox_inches="tight")

    @staticmethod
    def plot_podosome_associated_signals(
        result,
        save_path: Union[str] = None,
        kind: Literal["hexbin", "kde", "kde_smooth"] = "kde_smooth",
        show: bool = True,
        save: bool = True,
    ):
        signals = result.get_signals(podosome_associated=True, is_control=False)

        if not signals:
            print("No podosome-associated signals found.")
            return

        resolution_factor = 17.0
        dist = np.array([s.distance_to_podosome for s in signals]) / resolution_factor
        height = np.array([s.relative_signal_height for s in signals])

        df = pd.DataFrame({
            "DistToPodo": dist,
            "RelativeSignalHeight": height
        })

        # Define the Cyan Hot LUT from ImageJ
        cyan_hot_lut = [
            (0, 0, 0), (0, 1, 2), (0, 2, 5), (0, 4, 8), (0, 5, 11), (0, 7, 14), (0, 8, 17),
            (0, 10, 20), (0, 11, 23), (0, 12, 26), (0, 14, 29), (0, 15, 32), (0, 17, 35),
            (0, 18, 38), (0, 20, 41), (0, 21, 44), (0, 23, 47), (0, 24, 50), (0, 25, 53),
            (0, 27, 56), (0, 28, 59), (0, 30, 62), (0, 31, 65), (0, 33, 68), (0, 34, 71),
            (0, 36, 74), (0, 37, 77), (0, 38, 80), (0, 40, 83), (0, 41, 86), (0, 43, 89),
            (0, 44, 92), (0, 46, 95), (0, 47, 98), (0, 49, 101), (0, 50, 104), (0, 51, 107),
            (0, 53, 110), (0, 54, 113), (0, 56, 116), (0, 57, 119), (0, 59, 122), (0, 60, 125),
            (0, 61, 128), (0, 63, 131), (0, 64, 134), (0, 66, 137), (0, 67, 140), (0, 69, 143),
            (0, 70, 146), (0, 72, 149), (0, 73, 152), (0, 74, 155), (0, 76, 158), (0, 77, 161),
            (0, 79, 164), (0, 80, 167), (0, 82, 170), (0, 83, 173), (0, 85, 176), (0, 86, 179),
            (0, 87, 182), (0, 89, 185), (0, 90, 188), (0, 92, 191), (0, 93, 194), (0, 95, 197),
            (0, 96, 200), (0, 98, 203), (0, 99, 206), (0, 100, 209), (0, 102, 212), (0, 103, 215),
            (0, 105, 218), (0, 106, 221), (0, 108, 224), (0, 109, 227), (0, 110, 230), (0, 112, 233),
            (0, 113, 236), (0, 115, 239), (0, 116, 242), (0, 118, 245), (0, 119, 248), (0, 123, 255),
            (0, 123, 255), (0, 124, 255), (0, 126, 255), (0, 127, 255), (0, 129, 255), (0, 130, 255),
            (0, 132, 255), (0, 133, 255), (0, 135, 255), (0, 136, 255), (0, 138, 255), (0, 140, 255),
            (0, 141, 255), (0, 143, 255), (0, 144, 255), (0, 146, 255), (0, 147, 255), (0, 149, 255),
            (0, 150, 255), (0, 152, 255), (0, 153, 255), (0, 155, 255), (0, 157, 255), (0, 158, 255),
            (0, 160, 255), (0, 161, 255), (0, 163, 255), (0, 164, 255), (0, 166, 255), (0, 167, 255),
            (0, 169, 255), (0, 170, 255), (0, 172, 255), (0, 174, 255), (0, 175, 255), (0, 177, 255),
            (0, 178, 255), (0, 180, 255), (0, 181, 255), (0, 183, 255), (0, 184, 255), (0, 186, 255),
            (0, 187, 255), (0, 189, 255), (0, 191, 255), (0, 192, 255), (0, 194, 255), (0, 195, 255),
            (0, 197, 255), (0, 198, 255), (0, 200, 255), (0, 201, 255), (0, 203, 255), (0, 204, 255),
            (0, 206, 255), (0, 208, 255), (0, 209, 255), (0, 211, 255), (0, 212, 255), (0, 214, 255),
            (0, 215, 255), (0, 217, 255), (0, 218, 255), (0, 220, 255), (0, 222, 255), (0, 223, 255),
            (0, 225, 255), (0, 226, 255), (0, 228, 255), (0, 229, 255), (0, 231, 255), (0, 232, 255),
            (0, 234, 255), (0, 235, 255), (0, 237, 255), (0, 239, 255), (0, 240, 255), (0, 242, 255),
            (0, 243, 255), (0, 245, 255), (0, 246, 255), (0, 248, 255), (0, 249, 255), (0, 251, 255),
            (0, 255, 255), (0, 255, 255), (2, 255, 255), (5, 255, 255), (8, 255, 255), (11, 255, 255),
            (14, 255, 255), (17, 255, 255), (20, 255, 255), (23, 255, 255), (26, 255, 255), (29, 255, 255),
            (32, 255, 255), (35, 255, 255), (38, 255, 255), (41, 255, 255), (44, 255, 255), (47, 255, 255),
            (50, 255, 255), (53, 255, 255), (56, 255, 255), (59, 255, 255), (62, 255, 255), (65, 255, 255),
            (68, 255, 255), (71, 255, 255), (74, 255, 255), (77, 255, 255), (80, 255, 255), (83, 255, 255),
            (86, 255, 255), (89, 255, 255), (92, 255, 255), (95, 255, 255), (98, 255, 255), (101, 255, 255),
            (104, 255, 255), (107, 255, 255), (110, 255, 255), (113, 255, 255), (116, 255, 255), (119, 255, 255),
            (122, 255, 255), (125, 255, 255), (128, 255, 255), (131, 255, 255), (134, 255, 255), (137, 255, 255),
            (140, 255, 255), (143, 255, 255), (146, 255, 255), (149, 255, 255), (152, 255, 255), (155, 255, 255),
            (158, 255, 255), (161, 255, 255), (164, 255, 255), (167, 255, 255), (170, 255, 255), (173, 255, 255),
            (176, 255, 255), (179, 255, 255), (182, 255, 255), (185, 255, 255), (188, 255, 255), (191, 255, 255),
            (194, 255, 255), (197, 255, 255), (200, 255, 255), (203, 255, 255), (206, 255, 255), (209, 255, 255),
            (212, 255, 255), (215, 255, 255), (218, 255, 255), (221, 255, 255), (224, 255, 255), (227, 255, 255),
            (230, 255, 255), (233, 255, 255), (236, 255, 255), (239, 255, 255), (242, 255, 255), (245, 255, 255),
            (248, 255, 255), (251, 255, 255), (255, 255, 255)
        ]

        # Normalize RGB values to [0, 1] for Matplotlib
        cyan_hot_normalized = [(r/255, g/255, b/255) for r, g, b in cyan_hot_lut]
        cyan_hot_cmap = LinearSegmentedColormap.from_list("cyan_hot", cyan_hot_normalized)

        params = {
            "hexbin": {"kind": "hex", "cmap": cyan_hot_cmap, "height": 8},
            "kde": {"kind": "kde", "fill": True, "cmap": cyan_hot_cmap, "height": 8},
            "kde_smooth": {"kind": "kde", "fill": True, "cmap": cyan_hot_cmap, "levels": 100, "height": 8},
        }.get(kind, {})

        sns.set_theme(style="white")
        plt.style.use('dark_background')  # Set dark background for contrast

        # Create jointplot with transparent background
        plot = sns.jointplot(data=df, x="DistToPodo", y="RelativeSignalHeight", **params)

        # Set transparent background
        plot.figure.patch.set_alpha(0)
        plot.ax_joint.patch.set_alpha(0)
        plot.ax_marg_x.patch.set_alpha(0)
        plot.ax_marg_y.patch.set_alpha(0)

        ax_x, ax_y = plot.ax_marg_x, plot.ax_marg_y
        sns.histplot(dist, ax=ax_x, color="#FF4500", kde=False, alpha=0.6)  # OrangeRed for visibility
        sns.histplot(y=height, ax=ax_y, color="#FF4500", kde=False, alpha=0.6)

        std_x, std_y = np.std(dist), np.std(height)
        med_x, med_y = np.median(dist), np.median(height)

        ax_x.axvline(dist.mean() - std_x, color="white", linestyle="dashed", linewidth=1.2, alpha=0.8)
        ax_x.axvline(dist.mean() + std_x, color="white", linestyle="dashed", linewidth=1.2, alpha=0.8)
        ax_y.axhline(height.mean() - std_y, color="white", linestyle="dashed", linewidth=1.2, alpha=0.8)
        ax_y.axhline(height.mean() + std_y, color="white", linestyle="dashed", linewidth=1.2, alpha=0.8)

        ax_x.axvline(med_x, color="#FF4500", linewidth=1.5)
        ax_y.axhline(med_y, color="#FF4500", linewidth=1.5)

        ax_x.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        ax_y.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

        plot.figure.suptitle("Spatial Relationship of PLA Signals and Podosomes", fontsize=16, color="white")
        plot.figure.subplots_adjust(top=0.95)
        plot.ax_joint.set_xlabel("Distance to Podosome [μm]", color="white")
        plot.ax_joint.set_ylabel("Relative Signal Height", color="white")
        plot.ax_joint.grid(False)
        plot.ax_joint.tick_params(colors="white")

        plot.figure.text(
            0.8, 0.14, f"n = {len(dist)}", fontsize=12, ha='right', va='top', color="white",
            bbox=dict(facecolor='none', edgecolor='white', boxstyle='round,pad=0.5', alpha=0.8)
        )

        ax_x.text(
            0.05, 0.8, f"Std: {std_x:.2f}\nMedian: {med_x:.2f}", transform=ax_x.transAxes,
            fontsize=11, ha='left', va='top', color="white",
            bbox=dict(facecolor='none', edgecolor='white', boxstyle='round,pad=0.5', alpha=0.8)
        )

        ax_y.text(
            0.6, 0.98, f"Std: {std_y:.2f}\nMedian: {med_y:.2f}", transform=ax_y.transAxes,
            fontsize=11, ha='center', va='bottom', color="white",
            bbox=dict(facecolor='none', edgecolor='white', boxstyle='round,pad=0.5', alpha=0.8)
        )

        #plot.ax_joint.axhline(y=1.0, color="white", linestyle=(0, (3, 3)), linewidth=0.8, alpha=0.8)
        plot.ax_joint.text(
            x=plot.ax_joint.get_xlim()[1] * 0.8,
            y=1.02,
            s="Podosome Apex",
            fontsize=12, color="white", fontweight="medium", alpha=0.8
        )

        if save and save_path:
            plot.savefig(str(save_path), dpi=300, bbox_inches="tight", transparent=True)

        if show:
            plt.show()

    @staticmethod
    def plot_profiles(profiles, save_path=None, protein="F-Actin", cmap='afmhot', podosome_count=0,
                      radial_count=0, tick_fontsize=16, colorbar_fontsize=16, statbox_fontsize=16):
            
            mirrored_profiles = np.hstack([np.fliplr(profiles), profiles])

            fig, ax = plt.subplots(figsize=(10, 6))
            #cax = ax.imshow(mirrored_profiles, cmap=cmap, aspect='auto')

            from matplotlib.colors import Normalize
            from matplotlib.cm import get_cmap

            # Normalize data
            norm = Normalize(vmin=np.min(mirrored_profiles), vmax=np.max(mirrored_profiles))
            normalized = norm(mirrored_profiles)

            # Get colormap and convert to RGBA
            colormap = get_cmap(cmap)
            rgba_image = colormap(normalized)

            # Make dark areas more transparent
            rgba_image[..., 3] = normalized  # OR: 1 - normalized for dark = transparent

            # Show image with transparency
            cax = ax.imshow(rgba_image, aspect='auto')

            cbar = plt.colorbar(cax, label='')
            cbar.ax.tick_params(labelsize=colorbar_fontsize)

            plt.title(f'Radial Intensity Profiles of {protein} Signals')
            plt.xlabel('Relative Distance to Podosome Core (x/y)')
            plt.ylabel('Relative Distance to Podosome Core (z)')

            current_ylim = ax.get_ylim()

            yticks = np.linspace(current_ylim[0], current_ylim[1], 5)
            yticks_transformed = np.linspace(2.25, -2.25, 5)

            ax.set_yticks(yticks)
            ytick_labels = [f'{tick:.2f}' for tick in yticks_transformed]

            ytick_labels[0] = ''
            ytick_labels[-1] = ''

            ax.set_yticklabels(ytick_labels)

            current_xlim = ax.get_xlim()

            xticks = np.linspace(current_xlim[0], current_xlim[1], 5)
            xticks_transformed = np.linspace(-2.5, 2.5, 5)

            ax.set_xticks(xticks)
            xtick_labels = [f'{tick:.2f}' for tick in xticks_transformed]

            xtick_labels[0] = ''
            xtick_labels[-1] = ''

            ax.set_xticklabels(xtick_labels)

            plt.gca().invert_yaxis()

            ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)

            textstr = f'n Podosomes: {podosome_count}\nRadial Samples: {radial_count}'
            props = dict(boxstyle='round,pad=0.2', facecolor='lightgrey', alpha=0.6, edgecolor='none')
            #ax.text(0.97, 0.03, textstr, transform=ax.transAxes, fontsize=statbox_fontsize,
            #        verticalalignment='bottom', horizontalalignment='right', bbox=props)

            if save_path:
                plt.savefig(save_path, dpi=600, bbox_inches='tight', transparent=True)

                #plt.savefig(save_path, dpi=600, bbox_inches='tight')
            
            plt.close()

if __name__ == "__main__":

    pass