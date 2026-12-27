import datetime
from typing import Dict

import numpy as np
import pandas as pd
import numpy.typing as npt

class Curves:
    def __init__(self, ufr: float, precision: float, tau: float, initial_date: datetime.date, country: str) -> None:
        """
        Store the Smith-Wilson parameters and create the empty tables that hold the curve data.
        The tables are filled by set_observed_term_structure, calc_fwd_rates, project_forward_rate
        and calibrate_projected, which must be called in that order.

        Parameters
        ----------
        ufr: float
            Ultimate forward rate as a decimal. Ex. ufr = 0.042
        precision: float
            Stopping tolerance of the bisection used to calibrate alpha. Ex. precision = 1e-10
        tau: float
            Allowed gap between the extrapolated forward rate and the ufr at the convergence
            point. Ex. tau = 0.0001
        initial_date: datetime.date
            Modelling date of the run. Stored for reference, not used in the calculations.
        country: str
            Name of the country of the curve. Stored for reference, not used in the calculations.

        Returns
        -------
        None
        """

        self.initial_date = initial_date
        self.country = country
        self.start_date = pd.DataFrame(data=None)
        self.fwd_rates = pd.DataFrame(data=None)
        self.m_obs_ini = pd.DataFrame(data=None,index=None, columns=["Maturity"])
        self.r_obs_ini = pd.DataFrame(data= None, index=None, columns=["Yield"])
        self.m_obs = pd.DataFrame(data=None,index=None, columns=["Maturities_year_0"])
        self.r_obs = pd.DataFrame(data= None, index=None, columns=["Yield_year_0"])
        self.ufr = ufr
        self.precision = precision
        self.tau = tau
        self.alpha_ini = pd.DataFrame(data=None, columns=["Alpha_year"], dtype="float64")
        self.alpha = pd.DataFrame(data=None, columns=["Alpha_year_0"], dtype="float64")
        self.b = pd.DataFrame(data=None, columns=["Calibration_year_0"])
        self.yield_changes: Dict[int, float] = {}  # By the projection year from which each change counts

    def set_observed_term_structure(self, maturity_vec: npt.NDArray[np.float64], yield_vec: npt.NDArray[np.float64]) -> None:
        """
        Set the initial vector of liquid maturities and the coresponding yield rates into the curves class. Both vectors are saved as dataframes into
        The vector of maturities is saved into the m_obs_ini property.
        The vector of yields is saved into the r_obs_ini property.

        Parameters
        ----------
        self: Curves class instance
            The Curves class instance
        maturity_vec: np.ndarray
            List of maturities for which yields are provided
        yield_vec: np.ndarray
            List of yield rates for the maturities in maturity_vec

        Note that the current assumption is that the yields are provided for every year from time 0 to the end of the modelling window
        
        """
        
        self.m_obs_ini = pd.DataFrame(data= maturity_vec, index=None, columns=["Maturity"])
        self.r_obs_ini = pd.DataFrame(data= yield_vec, index=None, columns=["Yield"])


    def calc_fwd_rates(self) -> None:
        """
        Calculate 1-year forward rates using the initial yield curve and maturities provided.
        
        Parameters
        ----------
        self: Curves class instance
            The Curves class instance        
        """

        yields = np.asarray(self.r_obs_ini["Yield"], dtype=np.float64)
        maturities = np.asarray(self.m_obs_ini["Maturity"], dtype=np.float64)
        capitalisation = (1 + yields) ** maturities
        out = np.insert(capitalisation[1:] / capitalisation[:-1], 0, 1 + yields[0]) # First forward rate is equal to the first spot rate
        self.fwd_rates = pd.DataFrame(data=out, index=None, columns=["Forward"])


    def project_forward_rate(self, n_years: int) -> str | None:
        """
        Calculate the projected spot curve from the 1-year forward curve. Each column represents
        the spot curve starting 1 year later than the previous column. Calling this function populates
        the r_obs and m_obs property of the instance with the projected yields and maturities.

        Parameters
        ----------
        self: Curves class instance
            The Curves class instance with populated fwd_rates
        n_years: int
            The number of yearly curves, including the one at the modelling date (year 0), which is
            always calculated. Ex. n_years = 2 gives two columns, for years 0 and 1

        Returns
        -------
        str | None
            The text "N should be greater than 0" if n_years is negative, in which case nothing is
            calculated, otherwise None
        """

        if n_years<0:
            return "N should be greater than 0"

        # Calculate first spot rate and initiate the dataframe.
        # fwd_rates["Forward"] already holds 1 + fw (calc_fwd_rates stores the ratio of
        # capitalisation factors), so the spot rate is the geometric mean of those factors less
        # one. Adding 1 before the cumprod and subtracting 2 afterwards, as this line used to,
        # is only a first-order approximation of that and drifts as the forwards spread out.

        spot = self.fwd_rates["Forward"].cumprod()**(1/self.m_obs_ini["Maturity"])-1
        self.m_obs["Maturities_year_0"] = np.asarray(self.m_obs_ini["Maturity"], dtype=np.float64)
        self.r_obs["Yield_year_0"] = np.asarray(spot, dtype=np.float64)

        if n_years>=1:
            for year in range(1, n_years):
                maturities = self.m_obs_ini["Maturity"]-year
                spot = (self.fwd_rates["Forward"][year:].cumprod()**(1/maturities)-1)[year:]
                self.m_obs = self.m_obs.join(pd.Series(data=np.asarray(maturities, dtype=np.float64)[year:], index=None, name="Maturities_year_"+str(year)))
                self.r_obs = self.r_obs.join(pd.Series(data=np.asarray(spot, dtype=np.float64), index=None, name="Yield_year_"+str(year)))

    def calibrate_projected(self, n_years: int, ini_guess: float, end: float, max_iter: int) -> None:
        """
        Takes the projected yield curve from the m_obs and r_obs properties and uses the bisection algorithm
        to calibrate the alpha parameter of the Smith & Wilson algorithm. The calibration is done on the first
        n_years curves. The maximum number of iterations per each calibration is set by max_iter.
        
        The optimal value of the parameter alpha is saved into the alpha property.

        The optimized value of alpha together with other Smith&Wilson parameters and the projected yield curve
        are used to calculate the calibration vector b. This vector is saved into the property b.

        Parameters
        ----------
        self: Curves class instance
            The Curves class instance with populated ufr, tau, precision, r_obs and m_obs,
        
        n_years: int
            The number of yearly curves to calibrate, including the one at the modelling date
            (year 0). Ex. n_years = 2 calibrates years 0 and 1

        ini_guess: float
            Lower limit of the parameter alpha in the calibration

        end: float
            Upper limit of the parameter alpha in the calibration

        max_iter: int
            Maximum number of iteration of the calibration (bisection) algorithm 

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If no alpha up to end meets the tolerance tau (see bisection_alpha)
        """

        ufr = self.ufr
        tau = self.tau
        precision = self.precision


        # Time 0 calibration
        yield_head = "Yield_year_0"
        mat_head = "Maturities_year_0"
        calib_head = "Calibration_year_0"
        alpha_head = "Alpha_year_0"

        #r_obs = np.transpose(np.array(self.r_obs[yield_head])) # Obtain the yield curve
        r_obs = np.asarray(self.r_obs[yield_head], dtype=np.float64)
        #m_obs = np.transpose(np.array(self.m_obs[mat_head])) # Obtain the maturities curve
        m_obs = np.asarray(self.m_obs[mat_head], dtype=np.float64)

        # Calculate the calibration parameter alpha 
        alpha_optimized = [self.bisection_alpha(ini_guess, end, m_obs, r_obs, ufr, tau, precision, max_iter)]

        # Save the calibration parameter alpha
        self.alpha[alpha_head] = alpha_optimized

        b_calibrated = self.sw_calibrate(r_obs, m_obs, ufr, self.alpha[alpha_head][0])
        self.b[calib_head] = b_calibrated
        
        # All other projection periods except time 0
        for i_year in range(1, n_years):
            yield_head = "Yield_year_" + str(i_year)
            mat_head = "Maturities_year_" + str(i_year)
            calib_head = "Calibration_year_" + str(i_year)
            alpha_head = "Alpha_year_" + str(i_year)
            
            #r_obs = np.transpose(np.array(self.r_obs[yield_head]))[:-i_year] # Obtain the yield curve
            #m_obs = np.transpose(np.array(self.m_obs[mat_head]))[:-i_year]

            r_obs = np.asarray(self.r_obs[yield_head], dtype=np.float64)[:-i_year] # Obtain the yield curve
            m_obs = np.asarray(self.m_obs[mat_head], dtype=np.float64)[:-i_year]

            alpha_optimized = [self.bisection_alpha(ini_guess, end, m_obs, r_obs, ufr, tau, precision, max_iter)]
            self.alpha[alpha_head] = alpha_optimized

            b_calibrated = self.sw_calibrate(r_obs, m_obs, ufr, self.alpha[alpha_head][0])
            b_calibrated = np.append(b_calibrated, np.repeat(np.nan, i_year))
            
            self.b[calib_head] = b_calibrated

    def change_yields(self, proj_year: int, change: float) -> None:
        """
        Add the same change to the yields of every maturity, on the curve of proj_year and of every
        later year, as a scenario does. A later change comes on top of an earlier one. The
        calibration is not touched: retrieve_rates adds the changes to the yields that it returns.

        Parameters
        ----------
        proj_year: int
            The first projection year with the change, 1 or more: the curve at the modelling date
            is observed in the market. Ex. proj_year = 5
        change: float
            The change of the yields as a decimal. Ex. change = -0.01 for one percentage point less

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If proj_year is below 1
        """
        if proj_year < 1:
            raise ValueError("The curve at the modelling date cannot be changed")
        self.yield_changes[proj_year] = self.yield_changes.get(proj_year, 0.0) + change

    def retrieve_rates(self, proj_step: int, target_mat: npt.NDArray[np.float64], type: str, spread: float) -> pd.DataFrame | None:
        """
        Calculate rates for the target maturities from the Smith-Wilson curve calibrated for a
        projection year. The changes from change_yields up to that year and the spread are added to
        the interpolated or extrapolated yield, before it is converted to a capitalisation or
        discount factor.

        Parameters
        ----------
        proj_step: int
            Projection year of the curve (0 at the modelling date). calibrate_projected must have
            calibrated this year.
        target_mat: np.ndarray
            1-D array of maturities in years, measured from projection year proj_step and greater
            than 0. Ex. target_mat = [1.0, 2.5, 10.0]
        type: str
            The output to return: "Yield", "Capitalisation" or "Discount".
        spread: float
            Extra spread added to the yield as a decimal. Ex. spread = 0.01

        Returns
        -------
        pd.DataFrame | None
            One row per target maturity, with a single column named after type: the yield, or
            (1 + yield) ** target_mat for "Capitalisation", or (1 + yield) ** (-target_mat) for
            "Discount". None if type is any other value.
        """
    
        maturity_name = "Maturities_year_" + str(proj_step)
        calibration_name = "Calibration_year_" + str(proj_step)
        alpha_name = "Alpha_year_" + str(proj_step)
        calib_b = np.asarray(self.b[calibration_name].iloc[: len(self.b[calibration_name]) - proj_step], dtype=np.float64)
        calib_maturities = np.asarray(self.m_obs[maturity_name].iloc[: len(self.m_obs[maturity_name]) - proj_step], dtype=np.float64)
        calib_alpha = self.alpha[alpha_name][0]
        yield_change = sum(change for year, change in self.yield_changes.items() if year <= proj_step)
        yield_result = self.sw_extrapolate(target_mat, calib_maturities, calib_b, self.ufr, calib_alpha) + (spread + yield_change)

        if type == "Yield":
            return pd.DataFrame(data=yield_result,index=None, columns=["Yield"])
        elif type== "Capitalisation":
            return pd.DataFrame(data=(1+np.array(yield_result))**target_mat,index=None, columns=["Capitalisation"])
        elif type == "Discount":    
            return pd.DataFrame(data=(1+np.array(yield_result))**(-target_mat),index=None, columns=["Discount"])
        else:
            pass

    def sw_heart(self, u: npt.NDArray[np.float64], v: npt.NDArray[np.float64], alpha: float) -> npt.NDArray[np.float64]:
        """
        SWHEART Calculate the heart of the Wilson function.
        sw_heart(u, v, alpha) calculates the matrix H (Heart of the Wilson
        function) for maturities specified by vectors u and v. The formula is
        taken from the EIOPA technical specifications paragraph 132.
    
        Parameters
        ----------
            u: np.ndarray
                n_1 x 1 numpy array of maturities. Ex. u = [1; 3]
            v: np.ndarray
                n_2 x 1 numpy array of maturities. Ex. v = [1; 2; 3; 5]
            alpha: float
                the convergence speed parameter alpha. Ex. alpha = 0.05
    
        Returns
        -------
            np.ndarray 
                n_1 x n_2 numpy array matrix representing the Heart of the Wilson function for 
                selected maturities and parameter alpha. 
                H is calculated as in the paragraph 132 of the EIOPA documentation. 
    
        For more information see https://www.eiopa.europa.eu/sites/default/files/risk_free_interest_rate/12092019-technical_documentation.pdf
        """
    
        u_mat = np.tile(u, [v.size, 1]).transpose()
        v_mat = np.tile(v, [u.size, 1])
        return 0.5 * (alpha * (u_mat + v_mat) + np.exp(-alpha * (u_mat + v_mat)) - alpha * np.absolute(u_mat-v_mat) - np.exp(-alpha * np.absolute(u_mat-v_mat))); # Heart of the Wilson function from paragraph 132

    def sw_calibrate(self, r: npt.NDArray[np.float64], M: npt.NDArray[np.float64], ufr: float, alpha: float) -> npt.NDArray[np.float64]:
        """
        SWCALIBRATE Calculate the calibration vector using a Smith-Wilson algorithm
        b = sw_calibrate(r, T, ufr, alpha) calculates the vector b used for
        interpolation and extrapolation of rates.
        
        Parameters
        ----------
        r: np.ndarray
            n x 1 ndarray of rates, for which you wish to calibrate the algorithm. Each rate belongs to an observable zero coupon bond with a known maturity. Ex. r = [[0.0024], [0.0034]]
        M: np.ndarray
            n x 1 ndarray of maturities of bonds, that have rates provided in input (r). Ex. u=[[1], [3]]
        ufr: float
            float representing the ultimate forward rate. Ex. ufr = 0.042
        alpha: float
            float representing the convergence speed parameter alpha. Ex. alpha = 0.05

        Returns
        -------
        np.ndarray
            n x 1 ndarray array for the calibration vector needed to interpolate and extrapolate b =[[14], [-21]]
            rates

        For more information see https://www.eiopa.europa.eu/sites/default/files/risk_free_interest_rate/12092019-technical_documentation.pdf
        """
        C = np.identity(M.size)
        p = (1+r) **(-M)  # Transform rates to implied market prices of a ZCB bond
        d = np.exp(-np.log(1+ufr) * M)    # Calculate vector d described in paragraph 138
        Q = np.diag(d) @ C                  # Matrix Q described in paragraph 139
        q = C.transpose() @ d                         # Vector q described in paragraph 139
        H = self.sw_heart(M, M, alpha) # Heart of the Wilson function from paragraph 132

        return np.linalg.inv(Q.transpose() @ H @ Q) @ (p-q)          # Calibration vector b from paragraph 149
    
    def sw_extrapolate(self, m_target: npt.NDArray[np.float64], m_obs: npt.NDArray[np.float64], b: npt.NDArray[np.float64], ufr: float, alpha: float) -> npt.NDArray[np.float64]:
        """"
        SWEXTRAPOLATE Interpolate or/and extrapolate rates for targeted maturities using a Smith-Wilson algorithm.
        r = sw_extrapolate(m_target, m_obs, b, ufr, alpha) calculates the rates for maturities specified in M_Target using the calibration vector b.
        
        Parameters
        ----------
            m_target: np.ndarray
                k x 1 ndarray. Each element represents a bond maturity of interest. Ex. M_Target = [[1], [2], [3], [5]]
            m_obs: np.ndarray
                n x 1 ndarray. Observed bond maturities used for calibrating the calibration vector b. Ex. M_Obs = [[1], [3]]
            b: np.ndarray
                n x 1 ndarray calibration vector calculated on observed bonds.
            ufr: float
                float representing the ultimate forward rate.
                Ex. ufr = 0.042
            alpha: float
                float representing the convergence speed parameter alpha. Ex. alpha = 0.05
            rates.
        
        Returns
        -------
        np.ndarray
            k x 1 ndarray. Represents the targeted rates for a zero-coupon bond. Each rate belongs to a targeted zero-coupon bond with a maturity from T_Target. Ex. r = [0.0024; 0.0029; 0.0034; 0.0039]
        
        For more information see https://www.eiopa.europa.eu/sites/default/files/risk_free_interest_rate/12092019-technical_documentation.pdf
        """
        d = np.exp(-np.log(1+ufr) * m_obs)              # Vector d described in paragraph 138
        # Q = diag(d) from paragraph 139 is a diagonal matrix, so Q @ b is just d * b
        H = self.sw_heart(m_target, m_obs, alpha)       # Heart of the Wilson function from paragraph 132
        p_ufr = np.exp(-np.log(1+ufr) * m_target)       # UFR discount factors of the target maturities
        # Paragraph 147: p = p_ufr + diag(p_ufr) @ H @ Q @ b, with each diagonal matrix applied as an element-wise product
        p = p_ufr + p_ufr * (H @ (d * b))
        return p ** (-1/ m_target) -1 # Convert obtained prices to rates and return prices

    def g_alfa(self, m_obs: npt.NDArray[np.float64], r_obs: npt.NDArray[np.float64], ufr: float, alpha: float, tau: float) -> float:
        """
        Calculates the gap at the convergence point between the allowable tolerance tau and the curve extrapolated using the Smith-Wilson algorithm.
        interpolation and extrapolation of rates.
        
        Parameters
        ----------
        m_obs: np.ndarray
            n x 1 ndarray of maturities of bonds, that have rates provided in input (r). Ex. u=[[1], [3]]
        r_obs: np.ndarray
            n x 1 ndarray of rates, for which you wish to calibrate the algorithm. Each rate belongs to an observable Zero-Coupon Bond with a known maturity. Ex. r = [[0.0024], [0.0034]]
        ufr: float
            1 x 1 floating number, representing the ultimate forward rate. Ex. ufr = 0.042
        alpha: float
            1 x 1 floating number representing the convergence speed parameter alpha. Ex. alpha = 0.05
        tau: float
            1 x 1 floating number representing the allowed difference between ufr and actual curve. Ex. tau = 0.00001
        
        Returns
        -------
        float
            Representing the distance between ufr input and the maximum allowed discrepancy tau 

        Example of use:
            >>> import datetime
            >>> import numpy as np
            >>> from osem.CurvesClass import Curves
            >>> curves = Curves(ufr=0.04, precision=1e-10, tau=0.0001,
            ...                 initial_date=datetime.date(2026, 9, 30), country="Slovenia")
            >>> m_obs = np.array([1, 2, 4, 5, 6, 7])
            >>> r_obs = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
            >>> gap = curves.g_alfa(m_obs, r_obs, ufr=0.04, alpha=0.15, tau=0.0001)
            >>> round(float(gap), 10)
            -8.54421e-05

        For more information see https://www.eiopa.europa.eu/sites/default/files/risk_free_interest_rate/12092019-technical_documentation.pdf
        
        Implemented by Gregor Fabjan from Qnity Consultants on 17/12/2021.
        """
        
        U = max(m_obs)                                # Find maximum liquid maturity from input
        T = max(U + 40, 60)                             # Define the convergence point as defined in paragraph 120 and again in 157
        C = np.identity(m_obs.size)                   # Construct cash flow matrix described in paragraph 137 assuming the input is ZCB bonds with notional value of 1
        d = np.exp(-np.log(1 + ufr) * m_obs)            # Calculate vector d described in paragraph 138
        Q = np.diag(d) @ C                            # Matrix Q described in paragraph 139
        b = self.sw_calibrate(r_obs, m_obs, ufr, alpha)     # Calculate the calibration vector b using the equation from paragraph 149

        K = (1+alpha * m_obs @ Q@ b) / (np.sinh(alpha * m_obs.transpose())@ Q@ b) # Calculate kappa as defined in the paragraph 155
        return( alpha/np.abs(1 - K*np.exp(alpha*T))-tau) # Size of the gap at the convergence point between the allowable tolerance Tau and the actual curve. Defined in paragraph 158

    def bisection_alpha(self, x_start: float, x_end: float, m_obs: npt.NDArray[np.float64], r_obs: npt.NDArray[np.float64], ufr: float, tau: float, precision: float, max_iter: int) -> float | None:
        """
        Bisection root finding algorithm for finding the root of a function. The function here is the allowed difference between the ultimate forward rate and the extrapolated curve using Smith & Wilson.

        Parameters
        ----------
        x_start: float
            1 x 1 floating number representing the minimum allowed value of the convergence speed parameter alpha. Ex. alpha = 0.05
        x_end: float
            1 x 1 floating number representing the maximum allowed value of the convergence speed parameter alpha. Ex. alpha = 0.8
        m_obs: np.ndarray
            n x 1 ndarray of maturities of bonds, that have rates provided in input (r). Ex. u = [[1], [3]]
        r_obs: np.ndarray
            n x 1 ndarray of rates, for which you wish to calibrate the algorithm. Each rate belongs to an observable Zero-Coupon Bond with a known maturity. Ex. r = [[0.0024], [0.0034]]
        ufr: float
            1 x 1 floating number, representing the ultimate forward rate. Ex. ufr = 0.042
        tau: float
            1 x 1 floating number representing the allowed difference between ufr and actual curve. Ex. Tau = 0.00001
        precision: float
            1 x 1 floating number representing the stopping tolerance: the search ends when alpha is known to within precision. The smaller the number, the more accurate the estimation of the root. Ex. precision = 1e-10
        max_iter: int
            1 x 1 positive integer representing the maximum number of iterations allowed. This is to prevent an infinite loop in case the method does not converge to a solution         
        
        Returns
        -------
        float | None
            representing the optimal value of the parameter alpha: the smallest one in the interval for which the gap is within tau. None if the search has not ended after max_iter iterations

        Raises
        ------
        ValueError
            If the gap is still above tau at x_end, so that no alpha in the interval meets the tolerance

        Example of use:
            >>> import datetime
            >>> import numpy as np
            >>> from osem.CurvesClass import Curves
            >>> curves = Curves(ufr=0.04, precision=1e-10, tau=0.0001,
            ...                 initial_date=datetime.date(2026, 9, 30), country="Slovenia")
            >>> m_obs = np.array([1, 2, 4, 5, 6, 7])
            >>> r_obs = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
            >>> alpha = curves.bisection_alpha(x_start=0.05, x_end=0.5, m_obs=m_obs, r_obs=r_obs, ufr=0.04,
            ...                                tau=0.0001, precision=1e-10, max_iter=1000)
            >>> round(float(alpha), 6)
            0.115498

        For more information see https://www.eiopa.europa.eu/sites/default/files/risk_free_interest_rate/12092019-technical_documentation.pdf and https://en.wikipedia.org/wiki/Bisection_method
        
        Implemented by Gregor Fabjan from Qnity Consultants on 17/12/2021.
        """   

        y_start = self.g_alfa(m_obs, r_obs, ufr, x_start, tau) # Check if the initial point is a solution
        y_end = self.g_alfa(m_obs, r_obs, ufr, x_end, tau) # Check if the final point is a solution
        if np.abs(y_start) < precision:
            #self.alpha = xStart # If initial point already satisfies the conditions return start point
            return x_start
        if np.abs(y_end) < precision:
            #self.alpha = xEnd
            return x_end # If final point already satisfies the conditions return end point

        # g_alfa returns the gap at the convergence point less tau, and it falls as alpha grows,
        # so the constraint g(alpha) <= tau holds on an upper interval of the bracket. EIOPA asks
        # for the SMALLEST alpha that satisfies it, so the two unbracketed cases mean different
        # things and only one of them is an error. Without these checks the loop below never sees
        # a sign change, walks x_start all the way up to x_end and returns the LARGEST alpha in
        # the bracket, which is the opposite of what the rule prescribes.
        if y_start < 0:
            # The constraint is already met at the lower bound, so that bound is the answer.
            return x_start
        if y_end > 0:
            # The constraint is met nowhere in the bracket, so no admissible alpha exists here.
            raise ValueError(
                f"Alpha calibration has no admissible value in [{x_start}, {x_end}]: the gap at "
                f"the convergence point is {y_end + tau:.3e} even at alpha={x_end}, above the "
                f"tolerance tau={tau}. Widen the bracket."
            )

        i_iter = 0
        while i_iter <= max_iter:
            x_mid = (x_end+x_start)/2 # calculate mid-point 
            y_mid = self.g_alfa(m_obs, r_obs, ufr, x_mid, tau) # What is the solution at midpoint

            if (y_mid == 0 or (x_end-x_start)/2 < precision): # Solution found
                #self.alpha = xMid
                return x_mid
            else: # Solution not found
                i_iter += 1
                if np.sign(y_mid) == np.sign(y_start): # If the start point and the middle point have the same sign, then the root must be in the second half of the interval   
                    x_start = x_mid
                else: # If the start point and the middle point have a different sign than by mean value theorem the interval must contain at least one root
                    x_end = x_mid
        #self.alpha = None
        return None