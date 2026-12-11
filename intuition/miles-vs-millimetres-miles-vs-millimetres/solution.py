import numpy as np

def rescale(known, listings):
    known = np.array(known)
    listings = np.array(listings)
    known_scaled = (known - np.mean(known,axis=0))/np.std(known,axis=0)
    listings_scaled = (listings - np.mean(known,axis=0))/np.std(known,axis=0)
    return known_scaled, listings_scaled