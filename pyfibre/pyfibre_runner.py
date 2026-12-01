import logging
import os
from concurrent.futures import ProcessPoolExecutor

from traits.api import (
    HasStrictTraits, Bool, Float, Tuple, Int)

from pyfibre.core.base_multi_image_reader import WrongFileTypeError

logger = logging.getLogger(__name__)


def _process_single_image(file_set, analyser, reader, runner_params):
    """Função auxiliar isolada para paralelismo.
    Isolar essa função fora da classe ajuda a evitar problemas de Pickling (serialização).
    """
    try:
        multi_image = reader.load_multi_image(file_set)
    except (ImportError, WrongFileTypeError):
        return file_set, None, f'Cannot read image data for {file_set}'

    analyser.multi_image = multi_image

    try:
        # Analisa a imagem utilizando as opções do pyfibre_runner original
        databases = analyser.image_analysis(runner_params)
        return file_set, databases, None
    except Exception as err:
        import traceback
        return file_set, None, f'Cannot analyse image data for {file_set}: {str(err)}\n{traceback.format_exc()}'


class PyFibreRunner(HasStrictTraits):
    """ Set parameters for ImageAnalyser routines """

    #: Unit of scale to resize image
    scale = Float(1.25)

    #: Parameters for non-linear means algorithm
    #: (used to remove noise)
    p_denoise = Tuple((5, 35))

    #: Standard deviation of Gaussian smoothing
    sigma = Float(0.5)

    #: Metric for hysterisis segmentation
    alpha = Float(0.5)

    #: Toggles force overwrite of existing fibre network
    ow_network = Bool(False)

    #: Toggles force overwrite of existing segmentation
    ow_segment = Bool(False)

    #: Toggles force overwrite of existing metric analysis
    ow_metric = Bool(False)

    #: Toggles creation of figures
    save_figures = Bool(False)

    #: Toggles Otsu thresholding on SHG image
    shg_otsu = Bool(False)

    #: Toggles GMM thresholding on SHG image
    shg_gmm = Bool(False)

    #: Número de núcleos do processador a serem usados (-1 para todos)
    n_jobs = Int(1)

    def run(self, file_sets, analyser, reader):
        """Generator that returns databases of metrics from each image
        in dictionary. Analyses input image by calculating metrics and
        segmenting via FIRE algorithm

        Parameters
        ----------
        file_sets: list of IFileSet
            Contains file sets corresponding to each BaseMultiImage to
            be analysed
        analyser: BaseAnalyser
            Contains reference to MultiImage and analysis script
            to be performed
        reader: BaseMultiImageReader
            Contains loading routines for a BaseMultiImage class

        Yields
        ------
        databases: list of pd.DataFrame
            Calculated metrics for further analysis
        """

        # Define a quantidade máxima de instâncias de processamento
        max_workers = os.cpu_count() if self.n_jobs == -1 else self.n_jobs

        # Se max_workers for 1 ou menos, rodamos no modo antigo (Sequencial)
        if max_workers <= 1:
            for file_set in file_sets:

                try:
                    multi_image = reader.load_multi_image(file_set)
                except (ImportError, WrongFileTypeError):
                    logger.info(f'Cannot read image data for {file_set}')
                    continue

                analyser.multi_image = multi_image

                try:
                    logger.info(f"Processing image data for {file_set}")
                    databases = analyser.image_analysis(self)
                except Exception as err:
                    import traceback
                    logger.info(f'Cannot analyse image data for {file_set}:\n'
                                f'{traceback.format_exc()}')
                    continue

                yield databases

        # Caso contrário, rodamos com Paralelismo distribuindo as imagens
        else:
            logger.info(f"Iniciando processamento paralelo com {max_workers} núcleos...")

            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = []

                # Submete cada conjunto de imagens como uma tarefa independente para os núcleos
                for file_set in file_sets:
                    logger.info(f"Enfileirando image data for {file_set}")
                    future = executor.submit(
                        _process_single_image,
                        file_set,
                        analyser,
                        reader,
                        self
                    )
                    futures.append(future)

                # Coleta e retorna os resultados à medida em que cada imagem termina de processar
                for future in futures:
                    file_set, databases, error = future.result()
                    if error:
                        logger.info(error)
                    elif databases is not None:
                        logger.info(f"Finalizado processamento paralelo para {file_set}")
                        yield databases
