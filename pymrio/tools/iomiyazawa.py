"""Object for applying Miyazawa partitioning and calculate impact multipliers."""

# %%
import json
from pathlib import Path

import numpy as np
import pandas as pd

import pymrio.tools.iomath as iomath


# %%
class MiyazawaPartitioning:
    """Class for making a Miyazawa Partitioning."""

    def __init__(self, IOSystem=None, Y=None, A=None, x=None, L=None, IOSystem_meta=None, save_path=None) -> None:
        """
        Initialize the HEM class with the IOSystem or core IO data.

        Parameters
        ----------
        IOSystem : pymrio.IOSystem, optional
            An instance of the pymrio.IOSystem class containing the core IO data.
        Y : pd.DataFrame, optional
            Final demand matrix. If not provided, the one from the IOSystem will be used.
        A : pd.DataFrame, optional
            Input-output coefficients matrix. If not provided, the one from the IOSystem will be used.
        x : pd.DataFrame, optional
            Total output vector as a single column matrix, named indout.
            If not provided, the one from the IOSystem will be used.
        L : pd.DataFrame, optional
            Leontief inverse matrix. If not provided, it will be calculated from A.
        IOSystem_meta : dict, optional
            Metadata dictionary containing information about the IOSystem or partition.
        save_path : str or Path, optional
            Path to save the partition results. If not provided, it will be set to None.
        """
        if IOSystem is None:
            self.Y = Y
            self.A = A
            self.x = x
            self.L = L
            self.meta = {
                "IO System meta": IOSystem_meta,
            }
        else:
            self.Y = IOSystem.Y
            self.A = IOSystem.A
            self.x = IOSystem.x
            self.L = IOSystem.L
            self.meta = {
                "IO System meta": repr(IOSystem.meta),
            }

        self.save_path = Path(save_path or "./")
        self.L22 = None
        self.H = None

    def make_partition(
        self,
        regions: list = None,
        sectors: list = None,
        multipliers=True,
        Y=None,
        A=None,
        x=None,
        downstream_allocation_matrix="L12",
    ):
        """
        Make a Miyazawa Partitioning of the IOSystem from the perspective of the specified regions and sectors.

        Parameters
        ----------
        regions : list
            Regions of interest.
        sectors : list
            Sectors of interest.
        multipliers : bool, optional
            Whether to calculate multipliers. Defaults to True.
        Y : pd.DataFrame, optional
            Final demand matrix. If not provided, the one from the IOSystem will be used.
        A : pd.DataFrame, optional
            Input-output coefficients matrix. If not provided, the one from the IOSystem will be used.
        x : pd.DataFrame, optional
            Total output vector as a single column matrix, named indout.
            If not provided, the one from the IOSystem will be used.
        downstream_allocation_matrix : str, optional
            The matrix used to allocate downstream production. Defaults to "A12". Can be either "A12" or "L12".

        Returns
        -------
            None

        Notes
        -----
        The method raises a ValueError if either regions or sectors are not specified.
        The method raises a TypeError if the intensities are not a pandas Series or DataFrame.
        The method raises a ValueError if the save path is not provided.


        """
        self.meta.update(
            {
                "downstream_allocation_matrix": downstream_allocation_matrix,
                "multipliers": multipliers,
            }
        )
        self.regions_of_interest = regions
        self.sectors_of_interest = sectors

        # In case the user does not pass Y and A, use the ones from the IOSystem
        if Y is None:
            Y = self.Y
        if A is None:
            A = self.A
        if x is None:
            x = self.x

        if (regions is not None) & (sectors is not None):
            index_partition = pd.MultiIndex.from_product(iterables=[regions, sectors])

        elif (regions is None) & (sectors is not None):
            index_partition = pd.MultiIndex.from_product(
                iterables=[self.A.index.get_level_values(0).unique(), sectors]
            )
        elif (regions is not None) & (sectors is None):
            index_partition = pd.MultiIndex.from_product(
                iterables=[regions, self.A.index.get_level_values(1).unique()]
            )
        else:
            raise ValueError("Either regions or sectors must be specified, or both.")

        index_other = self.A.index.drop(index_partition)
        self.index_partition = index_partition
        self.index_other = index_other

        # Defining blocks
        Y1 = Y.loc[Y.index.isin(index_partition), :]
        Y2 = Y.loc[Y.index.isin(index_other), :]
        A11 = A.loc[A.index.isin(index_partition), A.columns.isin(index_partition)]
        A12 = A.loc[A.index.isin(index_partition), A.columns.isin(index_other)]
        A22 = A.loc[A.index.isin(index_other), A.columns.isin(index_other)]
        A21 = A.loc[A.index.isin(index_other), A.columns.isin(index_partition)]

        # Calculating intermediate matrices
        I11 = pd.DataFrame(
            data=np.eye(len(A11)),
            index=A11.index,
            columns=A11.columns,
        )

        if (self.L22 is not None) and (self.L22.index.equals(A22.index)) and (self.L22.columns.equals(A22.columns)):
            # If L22 is already provided, use it directly
            self.L22 = self.L22
        else:
            self.L22 = iomath.calc_L(A22)

        if (self.H is not None) and (self.H.index.equals(A11.index)) and (self.H.columns.equals(A11.columns)):
            # If H is already provided, use it directly
            self.H = self.H
        else:
            self.H = pd.DataFrame(
                data=np.linalg.inv(I11 - A11 - A12.dot(self.L22.dot(A21))), index=A11.index, columns=A11.columns
            )

        # Calculating different accounts
        self.production_downstream_all = pd.DataFrame(
            data=np.diag(v=self.L22.dot(Y2.sum(axis=1))), index=self.L22.index, columns=self.L22.index
        )

        # Allocating downstream production
        if downstream_allocation_matrix == "A12":
            self.downstream_allocation_matrix = A12

        elif downstream_allocation_matrix == "L12":
            if self.L is None:
                self.L = iomath.calc_L(A)
            L_no_self_loops = self.L - np.eye(self.L.shape[0])
            L12 = L_no_self_loops.loc[index_partition, index_other]
            L12_normalised = (
                L12
                .div(L12.sum(axis=0), axis=1)
                .replace(np.nan, 0)
                .loc[index_partition, index_other]
            )
            self.downstream_allocation_matrix = L12_normalised
        else:
            raise ValueError("Downstream allocation matrix must be either 'A12' or 'L12'.")

        self.production_downstream = self.downstream_allocation_matrix.dot(self.production_downstream_all)

        self.demand_final_diagonal = pd.DataFrame(data=np.diag(v=Y1.sum(axis=1)), index=Y1.index, columns=Y1.index)
        self.demand_intermediate = A12.dot(self.production_downstream_all)
        self.demand_intermediate_diagonal = pd.DataFrame(
            data=np.diag(v=A12.dot(self.production_downstream_all).sum(axis=1)),
            index=self.production_downstream.index,
            columns=self.production_downstream.index,
        )

        self.production = self.H.dot(other=(self.demand_final_diagonal + self.demand_intermediate_diagonal))
        self.production_upstream_first_tier = A21.dot(self.production)
        self.production_upstream = self.L22.dot(self.production_upstream_first_tier)

        if multipliers:
            self.M_production = self.production.div(x.loc[index_partition, "indout"], axis=0).replace(np.nan, 0)
            self.M_production_upstream_first_tier = self.production_upstream_first_tier.div(
                x.loc[index_partition, "indout"], axis=1
            ).replace(np.nan, 0)
            self.M_upstream = self.production_upstream.div(x.loc[index_partition, "indout"], axis=1).replace(
                np.nan, 0
            )
            self.M_downstream = self.production_downstream.div(x.loc[index_partition, "indout"], axis=0).replace(
                np.nan, 0
            )

        return self

    def calculate_impacts(self, intensities=None):
        """
        Calculate impacts spend-based impact factors using Miyazawa Partitioning multipliers.

        Parameters
        ----------
        intensities : pd.Series or pd.DataFrame
            Environmental intensities for the partitioned sectors and other sectors.
            If a Series, it should have the partitioned sectors as index.
            If a DataFrame, it should have the partition sectors as columns and other sectors as index.

        Raises
        ------
        TypeError
            If the intensities are not a pandas Series or DataFrame.

        """
        # Keep details, if intensities are a Series
        if type(intensities) is pd.Series:
            self.intensities = [intensities.name]
            self.impact_production = self.production.mul(intensities.loc[self.index_partition], axis=0)
            self.impact_upstream_first_tier = self.production_upstream_first_tier.mul(
                intensities.loc[self.index_other], axis=0
            )
            self.impact_upstream = self.production_upstream.mul(intensities.loc[self.index_other], axis=0)
            self.impact_downstream = self.production_downstream.mul(intensities.loc[self.index_other], axis=1)

            if self.meta["multipliers"]:
                self.M_impact_production = self.M_production.mul(intensities.loc[self.index_partition], axis=0)
                self.M_impact_upstream_first_tier = self.M_production_upstream_first_tier.mul(
                    intensities.loc[self.index_other], axis=0
                )
                self.M_impact_upstream = self.M_upstream.mul(intensities.loc[self.index_other], axis=0)
                self.M_impact_downstream = self.M_downstream.mul(intensities.loc[self.index_other], axis=1)

        # Drop details, if intensities are a DataFrame
        elif type(intensities) is pd.DataFrame:
            self.intensities = intensities.index.to_list()
            self.impact_production = intensities.loc[:, self.index_partition].dot(self.production)
            self.impact_upstream_first_tier = intensities.loc[:, self.index_other].dot(
                self.production_upstream_first_tier
            )
            self.impact_upstream = intensities.loc[:, self.index_other].dot(self.production_upstream)
            self.impact_downstream = self.production_downstream.dot(intensities.loc[:, self.index_other].T).T

            if self.meta["multipliers"]:
                self.M_impact_production = intensities.loc[:, self.index_partition].dot(self.M_production)
                self.M_impact_upstream_first_tier = intensities.loc[:, self.index_other].dot(
                    self.M_production_upstream_first_tier
                )
                self.M_impact_upstream = intensities.loc[:, self.index_other].dot(self.M_upstream)
                self.M_impact_downstream = self.M_downstream.dot(intensities.loc[:, self.index_other].T).T

        else:
            raise TypeError("Intensities must be either a pandas Series or a pandas DataFrame.")
        return self

    def save_partition(
            self,
            save_path=None,
            save_interim_matrices=True,
            save_production=True,
            save_multipliers=True,
            save_core_IO=False,
            save_details=False
        ):
        """
        Save the partitioning results to the specified path.

        Parameters
        ----------
        save_path : str or Path, optional
            Path to save the partitioning results. If not provided, the save path from the IOSystem will be used.
        save_interim_matrices : bool, optional
            Whether to save the interim matrices (L22, H, and downstream allocation matrix). Defaults to True.
        save_production : bool, optional
            Whether to save the production accounts (production, production_upstream_first_tier, production_upstream,
            and production_downstream). Defaults to True.
        save_multipliers : bool, optional
            Whether to save the multipliers (M_production, M_production_upstream_first_tier, M_upstream,
            and M_downstream). Defaults to True.
        save_core_IO : bool, optional
            Whether to save the core IO data (A and Y). Defaults to False.
        save_details : bool, optional
            Whether to save additional details like all downstream production,
            final demand diagonal, and intermediate demand diagonal. Defaults to False.

        Raises
        ------
        ValueError
            If no save path is provided.
        """
        if save_path is None:
            save_path = self.save_path

        if save_path is None:
            raise ValueError("No save path provided. Please provide a save path.")

        save_path = Path(save_path)
        self.save_path = save_path

        # Makes subfolders for individual regions and/or sectors,
        # if it is clearly that a single region and/or sector has been partitioned.
        # Will make sure that things are not overwritten, if multiple regions and/or sectors are partitioned in a loop.
        if self.regions_of_interest is None:
            n_regions = None
        else:
            n_regions = len(self.regions_of_interest)
        if self.sectors_of_interest is None:
            n_sectors = None
        else:
            n_sectors = len(self.sectors_of_interest)

        if (n_regions == 1) and (n_sectors == 1):
            sector_clean_name = (
                self.sectors_of_interest[0]
                .replace("/", "-slash-")
                .replace(";", "-semicolon-")
                .replace(":", "-colon-")
                .replace("\\", "-backslash-")
            )
            partition_save_path = save_path / f"{self.regions_of_interest[0]}_{sector_clean_name}"

        elif n_regions == 1:
            partition_save_path = save_path / f"{self.regions_of_interest[0]}"

        elif n_sectors == 1:
            sector_clean_name = (
                self.sectors_of_interest[0]
                .replace("/", "-slash-")
                .replace(";", "-semicolon-")
                .replace(":", "-colon-")
                .replace("\\", "-backslash-")
            )
            partition_save_path = save_path / f"{sector_clean_name}"

        else:
            partition_save_path = save_path

        self.partition_save_path = partition_save_path
        partition_save_path.mkdir(parents=True, exist_ok=True)

        (
            self.index_partition.to_frame().to_csv(
                partition_save_path / "index_partition.txt", sep="\t", index=False, header=False
            )
        )
        (
            self.index_other.to_frame().to_csv(
                partition_save_path / "index_other.txt", sep="\t", index=False, header=False
            )
        )

        if save_interim_matrices:
            self.L22.to_csv(partition_save_path / "L22.txt", sep="\t")
            self.H.to_csv(partition_save_path / "H.txt", sep="\t")
            (
                self.downstream_allocation_matrix.to_csv(
                    partition_save_path / f"{self.meta['downstream_allocation_matrix']}.txt", sep="\t"
                )
            )

        if save_production:
            self.production.to_csv(partition_save_path / "production.txt", sep="\t")
            (
                self.production_upstream_first_tier.to_csv(
                    partition_save_path / "production_upstream_first_tier.txt", sep="\t"
                )
            )
            self.production_upstream.to_csv(partition_save_path / "production_upstream.txt", sep="\t")
            self.production_downstream.to_csv(partition_save_path / "production_downstream.txt", sep="\t")

        if self.meta["multipliers"] & save_multipliers:
            self.M_production.to_csv(partition_save_path / "M_production.txt", sep="\t")
            (
                self.M_production_upstream_first_tier.to_csv(
                    partition_save_path / "M_production_upstream_first_tier.txt", sep="\t"
                )
            )
            self.M_upstream.to_csv(partition_save_path / "M_upstream.txt", sep="\t")
            self.M_downstream.to_csv(partition_save_path / "M_downstream.txt", sep="\t")

        if save_core_IO:
            self.A.to_csv(partition_save_path / "A.txt", sep="\t")
            self.Y.to_csv(partition_save_path / "Y.txt", sep="\t")

        if save_details:
            self.production_downstream_all.to_csv(partition_save_path / "production_downstream_all.txt", sep="\t")
            self.demand_final_diagonal.to_csv(partition_save_path / "demand_final_diagonal.txt", sep="\t")
            (
                self.demand_intermediate_diagonal.to_csv(
                    partition_save_path / "demand_intermediate_diagonal.txt", sep="\t"
                )
            )

        with open(partition_save_path / "meta.json", "w") as json_file:
            json.dump(self.meta, json_file, indent=4)

    def save_impacts(self, extension=None, specific_impact=None, save_production=True, save_multipliers=True):
        """
        Save the impacts of the partitioning to the specified path.

        Parameters
        ----------
        extension : str, optional
            Account name for the impacts. If not provided, the impacts will be saved in a general "impacts" folder.
        specific_impact : str, optional
            Specific impact name for the impacts. If provided, the impacts will be saved in a subfolder with this name.
        save_production : bool, optional
            Whether to save the production impacts (impact_production, impact_upstream_first_tier, impact_upstream,
            and impact_downstream). Defaults to True.
        save_multipliers : bool, optional
            Whether to save the multipliers impacts (M_impact_production, M_impact_upstream_first_tier,
            and M_impact_upstream, M_impact_downstream). Defaults to True.

        Raises
        ------
        ValueError
            If no save path is provided.

        """
        if (extension is None) & (specific_impact is None):
            save_path = Path(self.partition_save_path) / "impacts"
        elif (extension is None) & (specific_impact is not None):
            save_path = Path(self.partition_save_path) / "impacts" / specific_impact
        else:
            save_path = Path(self.partition_save_path) / "impacts" / extension

        save_path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.intensities).to_csv(save_path / "extensions.txt", sep="\t", index=False, header=False)
        if save_production:
            self.impact_production.to_csv(save_path / "impact_production.txt", sep="\t")
            self.impact_upstream_first_tier.to_csv(save_path / "impact_upstream_first_tier.txt", sep="\t")
            self.impact_upstream.to_csv(save_path / "impact_upstream.txt", sep="\t")
            self.impact_downstream.to_csv(save_path / "impact_downstream.txt", sep="\t")

        if self.meta["multipliers"] & save_multipliers:
            self.M_impact_production.to_csv(save_path / "M_impact_production.txt", sep="\t")
            self.M_impact_upstream_first_tier.to_csv(save_path / "M_impact_upstream_first_tier.txt", sep="\t")
            self.M_impact_upstream.to_csv(save_path / "M_impact_upstream.txt", sep="\t")
            self.M_impact_downstream.to_csv(save_path / "M_impact_downstream.txt", sep="\t")

# %%

def load_partition(partition_path, load_multipliers=True, load_core=True, load_details=True):
    """Load partition results from the specified path.

    Parameters
    ----------
    partition_path : str or Path
        Path to the partition results.
    load_multipliers : bool, optional
        Whether to load the multipliers (M_production, M_production_upstream_first_tier, M_upstream, M_downstream).
    load_core : bool, optional
        Whether to load the core IO data (A, Y).
    load_details : bool, optional
        Whether to load additional details
        (production_downstream_all, demand_final_diagonal, demand_intermediate_diagonal).

    Returns
    -------
    MiyazawaPartition
        An instance of the MiyazawaPartitioning class with the loaded partitioning results.
    """
    partition_path = Path(partition_path)

    if list(partition_path.glob("meta.json")):
        with open(partition_path / "meta.json") as json_file:
            meta = json.load(json_file)

    if list(partition_path.glob("index_partition.txt")):
        index_partition = pd.read_csv(partition_path / "index_partition.txt", sep="\t", header=None)
        if index_partition.shape[1] == 1:
            index_partition = pd.Index(index_partition.iloc[:, 0]).unique()
            dimensions = [0]
        elif index_partition.shape[1] == 2:
            index_partition = pd.MultiIndex.from_frame(index_partition)
            dimensions = [0, 1]

    if list(partition_path.glob("index_other.txt")):
        index_other = pd.read_csv(partition_path / "index_other.txt", sep="\t", header=None)
        if index_other.shape[1] == 1:
            index_other = pd.Index(index_other.iloc[:, 0]).unique()
        elif index_other.shape[1] == 2:
            index_other = pd.MultiIndex.from_frame(index_other)


    if list(partition_path.glob("L22.txt")):
        L22 = pd.read_csv(partition_path / "L22.txt", sep="\t", index_col=dimensions, header=dimensions)
    if list(partition_path.glob("H.txt")):
        H = pd.read_csv(partition_path / "H.txt", sep="\t", index_col=dimensions, header=dimensions)

    if list(partition_path.glob(f"{meta['downstream_allocation_matrix']}.txt")):
        downstream_allocation_matrix = pd.read_csv(
            partition_path / f"{meta['downstream_allocation_matrix']}.txt", sep="\t", index_col=dimensions, header=dimensions
        )

    if list(partition_path.glob("production.txt")):
        production = pd.read_csv(partition_path / "production.txt", sep="\t", index_col=dimensions, header=dimensions)
    if list(partition_path.glob("production_upstream_first_tier.txt")):
        production_upstream_first_tier = pd.read_csv(
            partition_path / "production_upstream_first_tier.txt", sep="\t", index_col=dimensions, header=dimensions
        )
    if list(partition_path.glob("production_upstream.txt")):
        production_upstream = pd.read_csv(
            partition_path / "production_upstream.txt", sep="\t", index_col=dimensions, header=dimensions
        )
    if list(partition_path.glob("production_downstream.txt")):
        production_downstream = pd.read_csv(
            partition_path / "production_downstream.txt", sep="\t", index_col=dimensions, header=dimensions
        )

    if load_multipliers:
        if list(partition_path.glob("M_production.txt")):
            M_production = pd.read_csv(partition_path / "M_production.txt", sep="\t", index_col=dimensions, header=dimensions)
        if list(partition_path.glob("M_production_upstream_first_tier.txt")):
            M_production_upstream_first_tier = pd.read_csv(
                partition_path / "M_production_upstream_first_tier.txt", sep="\t", index_col=dimensions, header=dimensions
            )
        if list(partition_path.glob("M_upstream.txt")):
            M_upstream = pd.read_csv(partition_path / "M_upstream.txt", sep="\t", index_col=dimensions, header=dimensions)
        if list(partition_path.glob("M_downstream.txt")):
            M_downstream = pd.read_csv(partition_path / "M_downstream.txt", sep="\t", index_col=dimensions, header=dimensions)

    if load_core:
        if list(partition_path.glob("A.txt")):
            A = pd.read_csv(partition_path / "A.txt", sep="\t", index_col=dimensions, header=dimensions)
        if list(partition_path.glob("Y.txt")):
            Y = pd.read_csv(partition_path / "Y.txt", sep="\t", index_col=dimensions, header=dimensions)

    if load_details:
        if list(partition_path.glob("production_downstream_all.txt")):
            production_downstream_all = pd.read_csv(
                partition_path / "production_downstream_all.txt", sep="\t", index_col=dimensions, header=dimensions
            )
        if list(partition_path.glob("demand_final_diagonal.txt")):
            demand_final_diagonal = pd.read_csv(
                partition_path / "demand_final_diagonal.txt", sep="\t", index_col=dimensions, header=dimensions
            )
        if list(partition_path.glob("demand_intermediate_diagonal.txt")): 
            demand_intermediate_diagonal = pd.read_csv(
                partition_path / "demand_intermediate_diagonal.txt", sep="\t", index_col=dimensions, header=dimensions
            )
    MiyazawaPartition = MiyazawaPartitioning()
    MiyazawaPartition.partition_save_path = partition_path
    MiyazawaPartition.meta = meta
    MiyazawaPartition.index_partition = index_partition
    MiyazawaPartition.index_other = index_other

    MiyazawaPartition.L22 = L22
    MiyazawaPartition.H = H

    MiyazawaPartition.downstream_allocation_matrix = downstream_allocation_matrix
    MiyazawaPartition.production = production
    MiyazawaPartition.production_upstream_first_tier = production_upstream_first_tier
    MiyazawaPartition.production_upstream = production_upstream
    MiyazawaPartition.production_downstream = production_downstream

    if load_multipliers:
        MiyazawaPartition.M_production = M_production
        MiyazawaPartition.M_production_upstream_first_tier = M_production_upstream_first_tier
        MiyazawaPartition.M_upstream = M_upstream
        MiyazawaPartition.M_downstream = M_downstream

    if load_core:
        MiyazawaPartition.A = A
        MiyazawaPartition.Y = Y

    if load_details:
        MiyazawaPartition.production_downstream_all = production_downstream_all
        MiyazawaPartition.demand_final_diagonal = demand_final_diagonal
        MiyazawaPartition.demand_intermediate_diagonal = demand_intermediate_diagonal

    return MiyazawaPartition
