The Space-Weather HMI Active Region Patch (SHARP) time series data from 860 flare producing HARPS are contained in the file SHARP_with_flares_data.hdf5, which contain the following variables:

TOTUSJH Total unsigned current helicity		
TOTUSJZ	Total unsigned vertical current 
SAVNCPP	Sum of the modulus of the net current per polarity 
USFLUX	Total unsigned flux 
ABSNJZH	Absolute value of the net current helicity 
TOTPOT	Proxy for total photospheric magnetic free energy density 
SIZE ACR Deprojected area of active pixels 
SIZE	Size of the active region in CEA projection
NPIX  	The number of CCD pixels in the patch
NACR	The number of strong LOS magnetic field pixels in the patch
MEANPOT	Proxy for mean photospheric excess magnetic energy density
SIZE	Projected area of the image in microhemispheres
MEANJZH	Current helicity (Bz contribution)
SHRGT45	Fraction of area with shear >45 degrees 
MEANSHR	Mean shear angle
MEANJZD	Vertical current density
MEANALP	Characteristic twist parameter alpha 
MEANGBT	Horizontal gradient of total field
MEANGAM	Mean angle of field from radial
MEANGBZ	Horizontal gradient of vertical field
MEANGBH	Horizontal gradient of horizontal field

These data are saved at a 12 minute cadence along with the timestamp attribute for each frame of the SHARP data called ’T_REC', which is of the format ‘YYYY.MM.DD_23:59:59_TAI’  

These data a saved in Hierarchical Data Format version 5 (HDF5). 



