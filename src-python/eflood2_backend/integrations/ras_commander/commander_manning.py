"""
🌿 RAS Commander Manning Values Analysis Module

Este módulo proporciona análisis avanzado de valores de Manning usando RAS Commander.
Extrae valores base y de calibración de modelos HEC-RAS.

Funcionalidades:
- Extracción de valores de Manning base
- Análisis de zonas de calibración
- Tablas completas de rugosidad
- Análisis estadístico de valores

Autor: eFlood2 Development Team
Versión: 0.1.0
"""

import logging
from typing import Dict, Any, List, Optional
import pandas as pd
from pathlib import Path

from .commander_utils import (
    ras_commander_required,
    handle_ras_exceptions,
    create_result_dict,
    safe_json_serialize,
)

# Configurar logging
logger = logging.getLogger(__name__)

try:
    from ras_commander import HdfLandCover, HdfMesh
    RAS_COMMANDER_AVAILABLE = True
    logger.info("Módulos de RAS Commander importados exitosamente")
except ImportError as e:
    RAS_COMMANDER_AVAILABLE = False
    logger.warning(f"RAS Commander no disponible: {e}")


class CommanderManningAnalyzer:
    """
    🌿 Analizador de valores de Manning usando RAS Commander
    
    Proporciona análisis completo de valores de rugosidad en modelos HEC-RAS,
    incluyendo valores base y zonas de calibración.
    """
    
    def __init__(self, hdf_file_path: str):
        """
        Inicializar el analizador de Manning
        
        Args:
            hdf_file_path: Ruta al archivo HDF de HEC-RAS
        """
        self.hdf_file_path = Path(hdf_file_path)
        
        if not self.hdf_file_path.exists():
            raise FileNotFoundError(f"Archivo HDF no encontrado: {hdf_file_path}")
        
        logger.info(f"CommanderManningAnalyzer initialized for: {hdf_file_path}")

    @ras_commander_required
    @handle_ras_exceptions
    def get_manning_values_table(self) -> Dict[str, Any]:
        """
        Obtiene valores reales de Manning's n desde el archivo HDF de geometría.

        Utiliza HdfLandCover para extraer los valores preprocesados de n por celda,
        la tabla de calibración por cobertura de suelo, y estadísticas por malla.

        Returns:
            Dict con valores reales de Manning del modelo HEC-RAS
        """
        try:
            # Valores de n por celda (los valores que HEC-RAS realmente usa)
            cell_df = HdfLandCover.get_preprocessed_mannings_n(str(self.hdf_file_path))

            # Tabla de calibración (clases de cobertura y sus valores de n)
            cal_df = HdfLandCover.get_mannings_calibration_table(str(self.hdf_file_path))

            # Estadísticas resumidas por malla
            stats_df = HdfLandCover.get_preprocessed_mannings_stats(str(self.hdf_file_path))

            data = {
                "cells": cell_df.to_dict(orient="records") if not cell_df.empty else [],
                "calibration_table": cal_df.to_dict(orient="records") if cal_df is not None and not cal_df.empty else [],
                "stats": stats_df.to_dict(orient="records") if not stats_df.empty else [],
                "total_cells": len(cell_df),
                "mesh_names": cell_df['mesh_name'].unique().tolist() if not cell_df.empty else [],
            }

            return create_result_dict(
                success=True,
                data=data,
                message=f"Valores de Manning's n extraídos para {len(cell_df)} celdas",
            )

        except Exception as e:
            logger.error(f"Error extrayendo tabla de Manning: {e}")
            return create_result_dict(
                success=False,
                error=f"Error extrayendo tabla de Manning: {str(e)}"
            )

    @ras_commander_required
    @handle_ras_exceptions
    def get_comprehensive_manning_analysis(self) -> Dict[str, Any]:
        """
        Análisis completo de valores de Manning usando datos reales del HDF.

        Returns:
            Dict con análisis completo de Manning incluyendo estadísticas,
            tabla de calibración y polígonos de regiones.
        """
        try:
            # Obtener datos base
            basic_result = self.get_manning_values_table()

            if not basic_result.get("success", False):
                return basic_result

            basic_data = basic_result.get("data", {})

            # Estadísticas ya vienen calculadas por HdfLandCover
            stats = basic_data.get("stats", [])

            # Intentar obtener polígonos de regiones de calibración
            region_polygons = []
            try:
                gdf = HdfLandCover.get_mannings_region_polygons(str(self.hdf_file_path))
                if gdf is not None and not gdf.empty:
                    region_polygons = gdf.drop(columns='geometry', errors='ignore').to_dict(orient='records')
            except Exception as e:
                logger.warning(f"No se pudieron obtener polígonos de regiones: {e}")

            # Obtener nombres de mallas
            mesh_areas = basic_data.get("mesh_names", [])

            return create_result_dict(
                success=True,
                data={
                    "cells": basic_data.get("cells", []),
                    "calibration_table": basic_data.get("calibration_table", []),
                    "total_cells": basic_data.get("total_cells", 0),
                    "statistics": stats,
                    "region_polygons": region_polygons,
                    "mesh_areas": mesh_areas,
                    "analysis_summary": {
                        "has_cell_values": basic_data.get("total_cells", 0) > 0,
                        "has_calibration_table": len(basic_data.get("calibration_table", [])) > 0,
                        "has_region_polygons": len(region_polygons) > 0,
                        "mesh_areas_count": len(mesh_areas),
                    }
                }
            )

        except Exception as e:
            logger.error(f"Error en análisis completo de Manning: {e}")
            return create_result_dict(
                success=False,
                error=f"Error en análisis completo de Manning: {str(e)}"
            )


# Funciones de utilidad para uso directo
@ras_commander_required
@handle_ras_exceptions
def quick_manning_analysis(hdf_file_path: str) -> Dict[str, Any]:
    """
    Análisis rápido de valores de Manning
    
    Args:
        hdf_file_path: Ruta al archivo HDF
        
    Returns:
        Dict con análisis de Manning
    """
    analyzer = CommanderManningAnalyzer(hdf_file_path)
    return analyzer.get_comprehensive_manning_analysis()


@ras_commander_required
@handle_ras_exceptions
def quick_manning_table(hdf_file_path: str) -> Dict[str, Any]:
    """
    Tabla rápida de valores de Manning
    
    Args:
        hdf_file_path: Ruta al archivo HDF
        
    Returns:
        Dict con tabla de Manning
    """
    analyzer = CommanderManningAnalyzer(hdf_file_path)
    return analyzer.get_manning_values_table()


def main():
    """Función principal para pruebas"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python commander_manning.py <hdf_file_path>")
        sys.exit(1)
    
    hdf_file_path = sys.argv[1]
    
    # Test del analizador de Manning
    analyzer = CommanderManningAnalyzer(hdf_file_path)
    
    # Test de análisis completo de Manning
    print("Analizando valores de Manning...")
    manning_result = analyzer.get_comprehensive_manning_analysis()
    print(f"Manning: {safe_json_serialize(manning_result)}")
    
    # Test de tabla de Manning
    print("\nObteniendo tabla de Manning...")
    table_result = analyzer.get_manning_values_table()
    print(f"Tabla Manning: {safe_json_serialize(table_result)}")


if __name__ == "__main__":
    main()
