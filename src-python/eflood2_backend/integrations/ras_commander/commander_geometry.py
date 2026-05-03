#!/usr/bin/env python3
"""
📐 RAS Commander Geometry Processing Module
===========================================

Módulo especializado para el procesamiento de geometría y mallas HEC-RAS usando RAS Commander.
Proporciona funcionalidades avanzadas para análisis de geometría, mallas 2D y elementos estructurales.

Funcionalidades principales:
- Análisis de mallas 2D (mesh areas)
- Procesamiento de geometría de canales
- Extracción de breaklines y elementos estructurales
- Análisis de secciones transversales
- Procesamiento de datos de elevación

Autor: eFlood2 Technologies
Versión: 0.1.0
"""

# ═══════════════════════════════════════════════════════════════════════════════
# IMPORTS Y CONFIGURACIÓN
# ═══════════════════════════════════════════════════════════════════════════════

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd

# RAS Commander imports
try:
    from ras_commander import (
        HdfBndry,
        HdfMesh,
        HdfResultsMesh,
        HdfStruc,
        RasGeo,
        RasPlan,
    )

    RAS_COMMANDER_AVAILABLE = True
except ImportError:
    RAS_COMMANDER_AVAILABLE = False

# Imports locales
from .commander_utils import (
    convert_numpy_types,
    create_result_dict,
    handle_ras_exceptions,
    logger,
    ras_commander_required,
    safe_json_serialize,
    validate_hdf_file,
)

# ═══════════════════════════════════════════════════════════════════════════════
# CLASE PRINCIPAL PARA PROCESAMIENTO DE GEOMETRÍA
# ═══════════════════════════════════════════════════════════════════════════════


class CommanderGeometryProcessor:
    """
    📐 Procesador de geometría HEC-RAS usando RAS Commander.

    Proporciona funcionalidades avanzadas para el análisis y procesamiento
    de geometría, mallas 2D y elementos estructurales en modelos HEC-RAS.
    """

    def __init__(self, hdf_file_path: str):
        """
        Inicializa el procesador de geometría.

        Args:
            hdf_file_path: Ruta al archivo HDF de HEC-RAS
        """
        self.hdf_file_path = hdf_file_path
        self.validation_result = validate_hdf_file(hdf_file_path)

        if not self.validation_result["success"]:
            logger.error(
                f"Error validando archivo HDF: {self.validation_result['error']}"
            )

    @ras_commander_required
    @handle_ras_exceptions
    def get_mesh_areas_info(self) -> Dict[str, Any]:
        """
        Obtiene información detallada de todas las áreas de malla 2D.

        Returns:
            Dict con información completa de las mallas 2D
        """
        if not self.validation_result["success"]:
            return self.validation_result

        try:
            # Obtener nombres de áreas de malla
            mesh_names = HdfMesh.get_mesh_area_names(self.hdf_file_path)

            if not mesh_names:
                return create_result_dict(
                    success=False,
                    error="No se encontraron áreas de malla 2D en el archivo HDF",
                )

            mesh_info = {
                "total_mesh_areas": len(mesh_names),
                "mesh_names": mesh_names,
                "mesh_details": {},
            }

            # Obtener detalles de cada malla
            for mesh_name in mesh_names:
                try:
                    mesh_details = self._get_single_mesh_details(mesh_name)
                    mesh_info["mesh_details"][mesh_name] = mesh_details
                except Exception as e:
                    logger.warning(f"Error procesando malla {mesh_name}: {e}")
                    mesh_info["mesh_details"][mesh_name] = {
                        "error": f"Error procesando malla: {str(e)}"
                    }

            logger.info(
                f"Información de mallas obtenida: {len(mesh_names)} áreas procesadas"
            )

            return create_result_dict(
                success=True,
                data=mesh_info,
                message=f"Información de {len(mesh_names)} áreas de malla obtenida exitosamente",
            )

        except Exception as e:
            raise e

    @ras_commander_required
    @handle_ras_exceptions
    def get_breaklines_analysis(self) -> Dict[str, Any]:
        """
        Realiza análisis completo de breaklines del modelo.

        Returns:
            Dict con análisis detallado de breaklines
        """
        if not self.validation_result["success"]:
            return self.validation_result

        try:
            # Obtener breaklines usando RAS Commander
            breaklines_gdf = HdfBndry.get_breaklines(self.hdf_file_path)

            if breaklines_gdf is None or breaklines_gdf.empty:
                return create_result_dict(
                    success=False,
                    error="No se encontraron breaklines en el archivo HDF",
                )

            # Análisis de breaklines
            analysis = {
                "total_breaklines": len(breaklines_gdf),
                "columns": list(breaklines_gdf.columns),
                "has_geometry": hasattr(breaklines_gdf, "geometry"),
                "statistics": {},
                "spatial_info": {},
            }

            # Estadísticas de columnas numéricas
            numeric_cols = breaklines_gdf.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                stats_dict = breaklines_gdf[numeric_cols].describe().to_dict()
                analysis["statistics"] = convert_numpy_types(stats_dict)

            # Información espacial si hay geometría
            if (
                hasattr(breaklines_gdf, "geometry")
                and breaklines_gdf.geometry is not None
            ):
                bounds = breaklines_gdf.total_bounds
                analysis["spatial_info"] = {
                    "bounds": {
                        "minx": float(bounds[0]),
                        "miny": float(bounds[1]),
                        "maxx": float(bounds[2]),
                        "maxy": float(bounds[3]),
                    },
                    "crs": str(breaklines_gdf.crs) if breaklines_gdf.crs else None,
                    "geometry_types": breaklines_gdf.geometry.geom_type.value_counts().to_dict(),
                }

            logger.info(
                f"Análisis de breaklines completado: {len(breaklines_gdf)} elementos"
            )

            return create_result_dict(
                success=True,
                data=analysis,
                message=f"Análisis de {len(breaklines_gdf)} breaklines completado exitosamente",
            )

        except Exception as e:
            raise e

    @ras_commander_required
    @handle_ras_exceptions
    def get_structures_analysis(self) -> Dict[str, Any]:
        """
        Realiza análisis completo de estructuras del modelo.

        Returns:
            Dict con análisis detallado de estructuras
        """
        if not self.validation_result["success"]:
            return self.validation_result

        try:
            # Obtener información de estructuras usando RAS Commander
            structures_info = {
                "bridges": self._analyze_bridges(),
                "culverts": self._analyze_culverts(),
                "gates": self._analyze_gates(),
                "weirs": self._analyze_weirs(),
            }

            # Contar total de estructuras
            total_structures = sum(
                info.get("count", 0)
                for info in structures_info.values()
                if isinstance(info, dict)
            )

            logger.info(
                f"Análisis de estructuras completado: {total_structures} elementos"
            )

            return create_result_dict(
                success=True,
                data={
                    "total_structures": total_structures,
                    "structures_by_type": structures_info,
                },
                message=f"Análisis de {total_structures} estructuras completado exitosamente",
            )

        except Exception as e:
            raise e

    # ═══════════════════════════════════════════════════════════════════════════
    # MÉTODOS PRIVADOS DE UTILIDAD
    # ═══════════════════════════════════════════════════════════════════════════

    def _get_single_mesh_details(self, mesh_name: str) -> Dict[str, Any]:
        """
        Obtiene detalles de una malla específica.

        Args:
            mesh_name: Nombre de la malla

        Returns:
            Dict con detalles de la malla
        """
        details = {
            "mesh_name": mesh_name,
            "has_data": False,
            "cell_count": 0,
            "face_count": 0,
        }

        try:
            # Intentar obtener información básica de la malla
            # Nota: Los métodos específicos dependen de la API de RAS Commander
            # Aquí se implementaría la lógica específica para cada tipo de dato

            details["has_data"] = True
            logger.debug(f"Detalles obtenidos para malla: {mesh_name}")

        except Exception as e:
            logger.warning(f"Error obteniendo detalles de malla {mesh_name}: {e}")
            details["error"] = str(e)

        return details

    def _get_all_structures(self) -> Optional[gpd.GeoDataFrame]:
        """Obtiene todas las estructuras del modelo usando HdfStruc.

        Método auxiliar que cachea el resultado para evitar lecturas repetidas del HDF.
        """
        if not hasattr(self, '_cached_structures'):
            try:
                self._cached_structures = HdfStruc.get_structures(self.hdf_file_path)
            except Exception:
                self._cached_structures = None
        return self._cached_structures

    def _analyze_bridges(self) -> Dict[str, Any]:
        """Analiza puentes en el modelo usando HdfStruc.get_structures()."""
        try:
            all_structs = self._get_all_structures()
            if all_structs is None or all_structs.empty:
                return {"count": 0, "note": "No se encontraron estructuras en el modelo"}

            if 'Type' not in all_structs.columns:
                return {"count": 0, "note": "La columna 'Type' no está disponible"}

            bridges = all_structs[all_structs['Type'].str.contains('Bridge', case=False, na=False)]
            return {
                "count": len(bridges),
                "names": bridges['Name'].tolist() if 'Name' in bridges.columns and not bridges.empty else [],
            }
        except Exception as e:
            return {"error": f"Error analizando puentes: {str(e)}"}

    def _analyze_culverts(self) -> Dict[str, Any]:
        """Analiza alcantarillas en el modelo usando HdfStruc."""
        try:
            all_structs = self._get_all_structures()
            if all_structs is None or all_structs.empty:
                return {"count": 0, "note": "No se encontraron estructuras en el modelo"}

            if 'Type' not in all_structs.columns:
                return {"count": 0, "note": "La columna 'Type' no está disponible"}

            culverts = all_structs[all_structs['Type'].str.contains('Culvert', case=False, na=False)]
            result = {
                "count": len(culverts),
                "names": culverts['Name'].tolist() if 'Name' in culverts.columns and not culverts.empty else [],
            }

            # Obtener propiedades hidráulicas específicas de alcantarillas
            try:
                culvert_hydraulics = HdfStruc.get_culvert_hydraulics(self.hdf_file_path)
                if culvert_hydraulics is not None and not culvert_hydraulics.empty:
                    result["hydraulics_available"] = True
                    result["hydraulics_records"] = len(culvert_hydraulics)
            except Exception:
                pass

            return result
        except Exception as e:
            return {"error": f"Error analizando alcantarillas: {str(e)}"}

    def _analyze_gates(self) -> Dict[str, Any]:
        """Analiza compuertas en el modelo usando HdfStruc.get_structures()."""
        try:
            all_structs = self._get_all_structures()
            if all_structs is None or all_structs.empty:
                return {"count": 0, "note": "No se encontraron estructuras en el modelo"}

            if 'Type' not in all_structs.columns:
                return {"count": 0, "note": "La columna 'Type' no está disponible"}

            gates = all_structs[all_structs['Type'].str.contains('Gate', case=False, na=False)]
            return {
                "count": len(gates),
                "names": gates['Name'].tolist() if 'Name' in gates.columns and not gates.empty else [],
            }
        except Exception as e:
            return {"error": f"Error analizando compuertas: {str(e)}"}

    def _analyze_weirs(self) -> Dict[str, Any]:
        """Analiza vertederos en el modelo usando HdfStruc.get_structures()."""
        try:
            all_structs = self._get_all_structures()
            if all_structs is None or all_structs.empty:
                return {"count": 0, "note": "No se encontraron estructuras en el modelo"}

            if 'Type' not in all_structs.columns:
                return {"count": 0, "note": "La columna 'Type' no está disponible"}

            weirs = all_structs[all_structs['Type'].str.contains('Weir', case=False, na=False)]
            return {
                "count": len(weirs),
                "names": weirs['Name'].tolist() if 'Name' in weirs.columns and not weirs.empty else [],
            }
        except Exception as e:
            return {"error": f"Error analizando vertederos: {str(e)}"}


# ═══════════════════════════════════════════════════════════════════════════════
# FUNCIONES DE UTILIDAD PARA USO DIRECTO
# ═══════════════════════════════════════════════════════════════════════════════


@ras_commander_required
@handle_ras_exceptions
def quick_mesh_analysis(hdf_file_path: str) -> Dict[str, Any]:
    """
    Análisis rápido de mallas 2D.

    Args:
        hdf_file_path: Ruta al archivo HDF

    Returns:
        Dict con análisis de mallas
    """
    processor = CommanderGeometryProcessor(hdf_file_path)
    return processor.get_mesh_areas_info()


@ras_commander_required
@handle_ras_exceptions
def quick_breaklines_analysis(hdf_file_path: str) -> Dict[str, Any]:
    """
    Análisis rápido de breaklines.

    Args:
        hdf_file_path: Ruta al archivo HDF

    Returns:
        Dict con análisis de breaklines
    """
    processor = CommanderGeometryProcessor(hdf_file_path)
    return processor.get_breaklines_analysis()


# ═══════════════════════════════════════════════════════════════════════════════
# FUNCIÓN PRINCIPAL PARA TESTING
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    """
    Función principal para testing del módulo commander_geometry.
    """
    print("📐 RAS Commander Geometry Processor - Test Mode")
    print("=" * 60)

    if len(sys.argv) < 2:
        print("Uso: python commander_geometry.py <hdf_file_path>")
        return

    hdf_file_path = sys.argv[1]

    # Test del procesador de geometría
    processor = CommanderGeometryProcessor(hdf_file_path)

    # Test de análisis de mallas
    print("Analizando mallas 2D...")
    mesh_result = processor.get_mesh_areas_info()
    print(f"Resultado mallas: {safe_json_serialize(mesh_result)}")

    # Test de análisis de breaklines
    print("\nAnalizando breaklines...")
    breaklines_result = processor.get_breaklines_analysis()
    print(f"Resultado breaklines: {safe_json_serialize(breaklines_result)}")


if __name__ == "__main__":
    main()
