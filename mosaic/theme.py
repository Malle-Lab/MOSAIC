import numpy as np
import scipy.stats as ss
import matplotlib.pyplot as plt
import matplotlib as mpl
from cycler import cycler
import seaborn as sns
#plt.style.use('svi.mplstyle')
plt.style.use("mosaic/mosaic.mplstyle")


# Different theme-colors
hex_colors = {"orange": "#FB8809",
              "lightred": "#D84420",
              "darkred": "#690001",
              "purple": "#7F32BD",
              "darkblue": "#002F6D",
              "blue": "#7F32BD",
              "lightblue": "#87BEFF"}

hex_colors = {"darkblue": "#2650CC",
              "blue": "#3D89DE",
              "lightblue": "#65C8E3",
              "lightgreen": "#81CE6D",
              "green": "#5F7B49",
              "darkgreen": "#29331A"}

hex_colors = {"lightblue": "#3FEDFD",
              "blue": "#127FF1",
              "purple": "#814CFF",
              "pink": "#F8D5FF",
              "orange": "#FF7D00",
              "yellow": "#E9CF04"}



class Theme():
    import matplotlib as mpl
    from cycler import cycler

    def __init__(self):
        self.themes = {"blue": ["#2650CC", "#3D89DE", "#65C8E3", "#81CE6D", "#5F7B49", "#29331A"],
                        "red": ["#FB8809", "#D84420", "#690001", "#7F32BD", "#002F6D","#7F32BD", "#87BEFF"],
                        "purple": ["#3FEDFD", "#127FF1", "#814CFF", "#F8D5FF","#FF7D00", "#E9CF04"],
                        "svi": [ "#AB008B", "#539027", "#012F7B","#333333",  "#9D790F","#4F2B8E", "#45656E",
                                 "#E995EB", "#BADE86", "#00A0D7","#899193", "#FFC114",  "#A48AD3","#82BDC9"]
                    }
        
        self.color = self.themes.get("red", [])
        mpl.rcParams.update({
            "axes.prop_cycle"     : cycler('color', self.color),
            "axes.spines.top"     : False,
            "axes.spines.right"   : False,
            "font.size"           : 14,
            "axes.titlesize"      : 14,
            "axes.labelsize"      : 12,
            "xtick.labelsize"     : 12,
            "ytick.labelsize"     : 12,
            "patch.edgecolor"     : "k", 
            "patch.force_edgecolor": True,
            "errorbar.capsize"    : 5,
            "lines.linewidth"     : 1,
        })


    def set_theme(self, theme_name):
        if theme_name not in self.themes.keys():
            self.color = self.themes["blue"]
        else:
            self.color = self.themes[theme_name]
            mpl.rcParams["axes.prop_cycle"] = cycler('color', self.color)


    def add_theme(self, theme_name, colors):
        if theme_name not in self.themes.keys():
            return
        else:
            self.themes[theme_name] = colors