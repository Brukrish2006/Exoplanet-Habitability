Reference            HWO Target Stars and Systems 2025 list (TSS25)              (Tuchow+, 2025)
================================================================================
HWO Target Stars and Systems: A Prioritized Community List of Potential Stellar Targets for the Habitable Worlds Observatory's ExoEarth Survey
    Tuchow, N.W., Harada, C.K., Mamajek, E.E., Tanner,A., Hinkel, N.R., Belikov, R., Sirbu, D., Ciardi, D.R., Stark, C.C., Morgan, R.M., Savransky, D., and Turmon, M.
   
================================================================================
ADC_Keywords: 
Keywords: 

Abstract: 

The HWO Target Stars and Systems 2025 (TSS25) list is a community-developed catalog of potential stellar targets for the Habitable Worlds Observatory (HWO) in its survey to directly image Earth-sized planets in the habitable zone. The TSS25 list categorizes potential HWO targets into priority tiers based on their likelihood to be surveyed and the necessity of obtaining observations of their stellar properties prior to the launch of the mission. This target list builds upon previous efforts to identify direct imaging targets and incorporates the results of multiple yield calculations assessing the science return of current design concepts for HWO.  The TSS25 list identifies a sample of target stars that are likely to be observed by HWO (Tiers 1 and 2), independent of assumptions about the mission's final architecture. These stars should be the focus of community precursor science efforts in order to mitigate risks and maximize the science output of HWO. This target list is publicly available and is a living catalog that will be continually updated leading up to the mission.

Description: 

delimited by ','
missing data and null values are given by the string ’null’
Unless specified, all astrophysical properties listed are from the HPIC 1.0 (Tuchow et al., 2024)


File Summary:
--------------------------------------------------------------------------------
 FileName       Lrecl  Records  Explanations
--------------------------------------------------------------------------------
ReadMe             80        .  This file
TSS25_list.dat    313    12944  


See also:
	
Byte-by-byte Description of file: TSS25_list.dat
--------------------------------------------------------------------------------
   Bytes Format    Units   Label       Explanations
--------------------------------------------------------------------------------
   1- 28   A28     ---     star_name   primary object identifier given by HPIC name
  30- 30   I1      ---     TSS_tier    highest priority tier that an object belongs to
  32- 46   F15.11  deg     ra          right ascension at epoch J2000 (decimal)
  48- 62   F15.11  deg     dec         declination at epoch J2000 (decimal)
  64- 85   F22.16  mas/yr  sy_pmra     proper motion in RA 
  87-108   F22.16  mas/yr  sy_pmdec    proper motion in DE 
 110-119   I10     ---     tic_id      Tess Input Catalog ID
 121-139   I19     ---     gaia_dr3_id Gaia DR3 ID
 141-146   I6      ---     hip_name    Hipparcos ID
 148-157   A10     ---     hd_name     Henry Draper Catalog ID
 159-181   A23     --- 	   tm_name     2MASS ID
 183-192   A10     ---     gj_name     Gliese designation
 194-224   A31     ---     simbad_name Name in the CDS Simbad database 
 226-244   F19.15  mas 	   sy_plx      parallax
 246-264   F19.16  pc      sy_dist     Distance
 266-287   E22.14  Lsun    st_lum      log10 stellar luminosity
 289-307   F19.16  ---     sy_vmag     Johnson V mag
---------------------------------------------------------------------------------


Acknowledgements:

References:

Tuchow, N. W., Stark, C. C., & Mamajek, E. (2024). HPIC: The Habitable Worlds Observatory Preliminary Input Catalog. The Astronomical Journal, 167(3), 139.

================================================================================
