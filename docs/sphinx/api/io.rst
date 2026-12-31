=========================================
:mod:`scpn_fusion.io` -- Data Interop
=========================================

The IO subpackage provides data-interoperability adapters for the IMAS
(Integrated Modelling & Analysis Suite) data exchange standard used in
the fusion community.

Bounded JSON and archive helpers do not load the optional IMAS/OMAS bridge.
The existing package adapter names load that bridge when requested; direct,
star and introspection imports retain their original objects.

Complete FAIR-MAST Magnetic Archives
------------------------------------

The complete magnetic archive surface preserves every source object, decoded
array and native clock. It is evidence transport only and carries no actuation
authority.

.. automodule:: scpn_fusion.io.mast_magnetic_archive_codec
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: scpn_fusion.io.mast_magnetic_archive
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: scpn_fusion.io.mast_magnetic_archive_acquisition
   :members:
   :undoc-members:
   :show-inheritance:

The separate qualification surface derives every supported mapping, applied
transform, Level-2 archive-grid, empirical-quality, identifier-correspondence,
source-validity and unresolved-field fact without granting phase or actuation
authority.

.. automodule:: scpn_fusion.io.mast_magnetic_qualification_codec
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: scpn_fusion.io.mast_magnetic_qualification
   :members:
   :undoc-members:
   :show-inheritance:

IMAS Connector
----------------

.. automodule:: scpn_fusion.io.imas_connector
   :members:
   :undoc-members:
   :show-inheritance:

Coordinate Conventions
----------------------

.. automodule:: scpn_fusion.io.cocos
   :members:
   :show-inheritance:

Equilibrium DeepONet Training Data
----------------------------------

.. automodule:: scpn_fusion.io.deeponet_training_data
   :members:
   :undoc-members:
   :show-inheritance:

Equilibrium DeepONet Recovery
-----------------------------

.. automodule:: scpn_fusion.io.deeponet_training_recovery
   :members:
   :undoc-members:
   :show-inheritance:

Equilibrium DeepONet Reports
----------------------------

.. automodule:: scpn_fusion.io.deeponet_training_report
   :members:
   :undoc-members:
   :show-inheritance:

Equilibrium DeepONet CLI
------------------------

.. automodule:: scpn_fusion.io.machine_conditioned_deeponet_cli
   :members:
   :undoc-members:
   :show-inheritance:
