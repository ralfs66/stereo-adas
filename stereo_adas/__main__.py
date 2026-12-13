"""Live stereo ADAS for two forward USB cameras.

  python -m stereo_adas

Opens a window where you pick the left and right cameras, set the distance
between them in centimeters, and preview both pictures. Start ADAS adds the
lane corridor, distances, and GO / SLOW / BRAKE.
"""

from .gui import main

if __name__ == "__main__":
    main()
