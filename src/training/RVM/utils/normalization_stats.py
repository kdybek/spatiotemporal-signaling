"""Per-channel intensity statistics of the geminin_drugs and chemotherapy datasets.

Generated from src/dataset/geminin_drugs_stats.json and src/dataset/chemotherapy_stats.json
(computed by examine_dataset.py) - do not edit by hand.

The statistics were computed on the TRAIN split AFTER the transforms
"arcsinh butterworth" (examine_dataset.py defaults: arcsinh_cofactor=5.0,
butterworth_cutoff=0.2, butterworth_order=2, per_frame_butterworth=True), so the
"global_norm" / "experiment_norm" transforms are only meaningful when applied after
exactly that preprocessing.

GEMININ_DRUGS_GLOBAL_CHANNEL_STATS / CHEMOTHERAPY_GLOBAL_CHANNEL_STATS are the dataset-wide
statistics of each dataset. global_norm uses the geminin_drugs ones. The chemotherapy dataset has
no Geminin channel, so its global statistics have no Ch_Geminin entry.

EXPERIMENT_CHANNEL_STATS holds the experiments of both datasets, keyed by experiment name, i.e.
the last component of metadata["Path"]. Channels that were not recorded in an experiment are
omitted.
"""

GEMININ_DRUGS_GLOBAL_CHANNEL_STATS = {
    "Ch_AKT-KTR": {"mean": 6.344773292541504, "std": 0.5240649580955505},
    "Ch_ERK-KTR": {"mean": 6.611674785614014, "std": 1.006008267402649},
    "Ch_Geminin": {"mean": 4.563348293304443, "std": 0.6853934526443481},
    "Ch_H2B": {"mean": 5.41298770904541, "std": 0.8275633454322815},
}

CHEMOTHERAPY_GLOBAL_CHANNEL_STATS = {
    "Ch_AKT-KTR": {"mean": 6.326543807983398, "std": 1.119196891784668},
    "Ch_ERK-KTR": {"mean": 6.158595085144043, "std": 1.168203592300415},
    "Ch_H2B": {"mean": 4.871713638305664, "std": 0.710797131061554},
}

EXPERIMENT_CHANNEL_STATS = {
    # geminin_drugs
    "2019-02-22_Exp1_Ctx-Gef-Sor": {
        "Ch_ERK-KTR": {"mean": 6.083251476287842, "std": 0.9049853086471558},
        "Ch_Geminin": {"mean": 4.178114891052246, "std": 0.32053521275520325},
        "Ch_H2B": {"mean": 6.000890731811523, "std": 0.289654403924942},
    },
    "2019-02-24_Exp2_Tra-Shc-Pic": {
        "Ch_ERK-KTR": {"mean": 6.266994476318359, "std": 0.7113966941833496},
        "Ch_Geminin": {"mean": 4.173145294189453, "std": 0.28485795855522156},
        "Ch_H2B": {"mean": 6.019253730773926, "std": 0.25445085763931274},
    },
    "2019-02-26_Exp3_Azd53-Bez-Azd85": {
        "Ch_ERK-KTR": {"mean": 6.151448726654053, "std": 0.726502001285553},
        "Ch_Geminin": {"mean": 4.200264930725098, "std": 0.30265629291534424},
        "Ch_H2B": {"mean": 5.984652042388916, "std": 0.21686188876628876},
    },
    "2019-03-08_Exp1_Ctx-Gef-Sor": {
        "Ch_ERK-KTR": {"mean": 6.058756351470947, "std": 0.9668436646461488},
        "Ch_Geminin": {"mean": 4.114328384399414, "std": 0.2583671510219574},
        "Ch_H2B": {"mean": 5.940809726715088, "std": 0.22556298971176147},
    },
    "2019-03-10_Exp2_Tra-Shc-Pic": {
        "Ch_ERK-KTR": {"mean": 6.26877498626709, "std": 0.5556083917617798},
        "Ch_Geminin": {"mean": 4.121275424957275, "std": 0.2499689757823944},
        "Ch_H2B": {"mean": 6.008088111877441, "std": 0.19427357614040375},
    },
    "2019-03-23_Exp3_Azd53-Bez-Azd85": {
        "Ch_ERK-KTR": {"mean": 7.092031002044678, "std": 0.7571106553077698},
        "Ch_Geminin": {"mean": 4.894405841827393, "std": 0.47362932562828064},
        "Ch_H2B": {"mean": 5.689037799835205, "std": 0.8008717894554138},
    },
    "2019-04-12_Exp1_Ctx-Gef-Sor": {
        "Ch_ERK-KTR": {"mean": 6.919556140899658, "std": 1.0127216577529907},
        "Ch_Geminin": {"mean": 4.217022895812988, "std": 0.33062317967414856},
        "Ch_H2B": {"mean": 4.6413750648498535, "std": 0.6562091112136841},
    },
    "2019-04-26_Exp2_Tra-Shc-Pic": {
        "Ch_ERK-KTR": {"mean": 7.289513111114502, "std": 0.9474064707756042},
        "Ch_Geminin": {"mean": 4.709488868713379, "std": 0.4508257508277893},
        "Ch_H2B": {"mean": 5.328733444213867, "std": 0.7730588316917419},
    },
    "2019-05-03_Exp3_Azd53-Bez-Azd85": {
        "Ch_ERK-KTR": {"mean": 7.6135334968566895, "std": 0.672363817691803},
        "Ch_Geminin": {"mean": 5.245548725128174, "std": 0.7621670961380005},
        "Ch_H2B": {"mean": 5.488863945007324, "std": 0.81059730052948},
    },
    "2019-05-18_Exp1_Ctx-Gef-Sor_NoGem_FoXO": {
        "Ch_AKT-KTR": {"mean": 6.463828086853027, "std": 0.5044090747833252},
        "Ch_ERK-KTR": {"mean": 7.088240146636963, "std": 1.1736184358596802},
        "Ch_H2B": {"mean": 5.224552631378174, "std": 0.8343142867088318},
    },
    "2019-05-26_Exp2_Tra-Shc-Pic_NoGemFoXO": {
        "Ch_AKT-KTR": {"mean": 6.3267292976379395, "std": 0.5006099343299866},
        "Ch_ERK-KTR": {"mean": 6.613216876983643, "std": 1.203251600265503},
        "Ch_H2B": {"mean": 5.091115474700928, "std": 0.8387901782989502},
    },
    "2019-05-31_Exp3_Azd53-Bez-Azd85_NoGemFoXO": {
        "Ch_AKT-KTR": {"mean": 6.127506732940674, "std": 0.4727441072463989},
        "Ch_ERK-KTR": {"mean": 6.565446853637695, "std": 1.1578783988952637},
        "Ch_H2B": {"mean": 4.900542736053467, "std": 0.7501457929611206},
    },
    "2019-06-07_Exp2_Tra-Shc-Pic_NoGemFoXO": {
        "Ch_AKT-KTR": {"mean": 6.479044437408447, "std": 0.5603815913200378},
        "Ch_ERK-KTR": {"mean": 6.895257472991943, "std": 1.190009593963623},
        "Ch_H2B": {"mean": 5.205883502960205, "std": 0.8704143166542053},
    },
    "2020-07-06_E545KandH1047R_Geminin_ERK_drugs": {
        "Ch_ERK-KTR": {"mean": 6.6913743019104, "std": 0.635260820388794},
        "Ch_Geminin": {"mean": 5.444513320922852, "std": 0.41304370760917664},
        "Ch_H2B": {"mean": 4.314070224761963, "std": 0.4112151265144348},
    },
    "2020-07-10_E545KandH1047R_Geminin_ERK_drugs": {
        "Ch_ERK-KTR": {"mean": 6.931107521057129, "std": 0.6609882712364197},
        "Ch_Geminin": {"mean": 5.627851963043213, "std": 0.5442133545875549},
        "Ch_H2B": {"mean": 4.4195637702941895, "std": 0.4901500940322876},
    },
    # chemotherapy
    "2018-10-29_MCF10Awt_H2B-miRFP_ERKKTR-Turq_FoxO-NeonGreen_40xAir_T5min_NoAcuteStim_7h-starving_with_inhibitors+CO2": {
        "Ch_AKT-KTR": {"mean": 6.204649448394775, "std": 0.7671086192131042},
        "Ch_ERK-KTR": {"mean": 6.774544715881348, "std": 1.055001139640808},
        "Ch_H2B": {"mean": 4.832129001617432, "std": 0.4812420904636383},
    },
    "2019-10-19_MCF10A-WT-Etoposide_H2B-miRFP_ERKKTR-Turq_FoxO-NeonGreen_40xAir_T5min+CO2": {
        "Ch_AKT-KTR": {"mean": 6.586098670959473, "std": 0.37606945633888245},
        "Ch_ERK-KTR": {"mean": 7.7795090675354, "std": 0.48309728503227234},
        "Ch_H2B": {"mean": 5.465760231018066, "std": 0.8111305832862854},
    },
    "2020-01-21_MCF10A-WT_H2B-ERK-FOX_Dox-EGFRi-MAPKi_20xAir_T5min+CO2": {
        "Ch_AKT-KTR": {"mean": 7.973746299743652, "std": 0.8096359968185425},
        "Ch_ERK-KTR": {"mean": 7.566248893737793, "std": 0.5197347402572632},
        "Ch_H2B": {"mean": 5.617676258087158, "std": 0.7401041388511658},
    },
    "2020-01-28_MCF10A-WT_H2B-ERK-FOX_Dox-EGFRi-MAPKi_20xAir_T5min+CO2": {
        "Ch_AKT-KTR": {"mean": 8.565792083740234, "std": 0.4587792754173279},
        "Ch_ERK-KTR": {"mean": 7.34522819519043, "std": 0.5505730509757996},
        "Ch_H2B": {"mean": 5.481243133544922, "std": 0.7214033007621765},
    },
    "2021-07-01_MCF10Amut_H2B-ERKKTRturq-FoxoNGreen_Batimastat_20x_T5min": {
        "Ch_AKT-KTR": {"mean": 6.651360034942627, "std": 0.5461157560348511},
        "Ch_ERK-KTR": {"mean": 5.895230293273926, "std": 0.7380383610725403},
        "Ch_H2B": {"mean": 4.542961597442627, "std": 0.5232104659080505},
    },
    "2021-07-02_MCF10Amut_H2B-ERKKTRturq-FoxoNGreen_Doxorubicin_20x_T5min": {
        "Ch_AKT-KTR": {"mean": 6.728073596954346, "std": 0.5141128897666931},
        "Ch_ERK-KTR": {"mean": 5.806450843811035, "std": 0.7160583138465881},
        "Ch_H2B": {"mean": 4.622128486633301, "std": 0.502977728843689},
    },
    "2021-07-23_MCF10Amut_H2B-ERKKTRturq-FoxoNGreen_Batimastat_20x_T5min": {
        "Ch_AKT-KTR": {"mean": 5.326531410217285, "std": 0.49697765707969666},
        "Ch_ERK-KTR": {"mean": 5.82492733001709, "std": 0.8543097376823425},
        "Ch_H2B": {"mean": 4.434088230133057, "std": 0.5216062068939209},
    },
    "2021-07-29_MCF10Amut_H2B-ERKKTRturq-FoxoNGreen_Doxorubicin_20x_T5min": {
        "Ch_AKT-KTR": {"mean": 5.235435485839844, "std": 0.45003175735473633},
        "Ch_ERK-KTR": {"mean": 5.470585346221924, "std": 0.8385894298553467},
        "Ch_H2B": {"mean": 4.412581920623779, "std": 0.4570716321468353},
    },
    "2021-09-15_MCF10Amut_H2B-ERKKTRturq-FoxoNGreen_DoxorubicinBatimastat_20x_T5min": {
        "Ch_AKT-KTR": {"mean": 6.120577335357666, "std": 0.4989250898361206},
        "Ch_ERK-KTR": {"mean": 5.23317813873291, "std": 0.6107524037361145},
        "Ch_H2B": {"mean": 4.425596714019775, "std": 0.41288986802101135},
    },
    "2021-09-17_MCF10Amut_H2B-ERKKTRturq-FoxoNGreen_DoxorubicinBatimastat_20x_T5min": {
        "Ch_AKT-KTR": {"mean": 4.998245716094971, "std": 0.5325629115104675},
        "Ch_ERK-KTR": {"mean": 5.890122413635254, "std": 0.7859310507774353},
        "Ch_H2B": {"mean": 4.435891628265381, "std": 0.5155750513076782},
    },
    "2022-03-15_MCF10Amut_H2B-ERKKTRturq-FoxoNGreen_DoxorubicinBatimastat_20x_T5min": {
        "Ch_AKT-KTR": {"mean": 6.191585063934326, "std": 0.634791910648346},
        "Ch_ERK-KTR": {"mean": 5.474528789520264, "std": 0.7838680148124695},
        "Ch_H2B": {"mean": 4.972867012023926, "std": 0.47704803943634033},
    },
    "2022-06-07_MCF10A_WTandPIK3CAH1047R_H2B-ERKturq_FoxoNGreen_ChemoDrugs_20x_T5min": {
        "Ch_AKT-KTR": {"mean": 5.938935279846191, "std": 0.46717938780784607},
        "Ch_ERK-KTR": {"mean": 4.812926769256592, "std": 0.8849349617958069},
        "Ch_H2B": {"mean": 5.0286030769348145, "std": 0.6043731570243835},
    },
    "2022-06-14_MCF10A_WTandPIK3CAH1047R_H2B-ERKturq_FoxoNGreen_DoxInhib_20x_T5min": {
        "Ch_AKT-KTR": {"mean": 6.273151874542236, "std": 0.4331014156341553},
        "Ch_ERK-KTR": {"mean": 5.973018646240234, "std": 0.6848579049110413},
        "Ch_H2B": {"mean": 5.1644110679626465, "std": 0.5745816826820374},
    },
}
