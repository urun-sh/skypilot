"""Unit tests for the fork-only gcp.vm_service_account knob.

Unset, GCP instances keep SkyPilot's managed skypilot-v1 account (discovered,
created and granted roles as upstream does). Set, the configured account is
attached and SkyPilot makes no IAM calls at all, so it can never re-grant the
roles its owner withheld.
"""
# pylint: disable=protected-access
from unittest import mock

import pytest
from test_gcp_nested_virtualization import _setup_common_mocks

from sky import skypilot_config
from sky.provision import common
from sky.provision.gcp import config as gcp_config
from sky.utils import common_utils
from sky.utils import config_utils
from sky.utils import schemas

_SA = 'vm-runtime@my-project.iam.gserviceaccount.com'


def _provision_config(provider_config, node_config=None):
    return common.ProvisionConfig(provider_config=provider_config,
                                  authentication_config={},
                                  docker_config={},
                                  node_config=node_config or
                                  {'machineType': 'g2-standard-8'},
                                  count=1,
                                  tags={},
                                  resume_stopped_nodes=False,
                                  ports_to_open_on_launch=None)


def test_configured_account_is_attached_without_iam_calls():
    crm, iam = mock.MagicMock(), mock.MagicMock()
    config = _provision_config({
        'project_id': 'my-project',
        'vm_service_account': _SA,
    })

    iam_role = gcp_config._configure_iam_role(config, crm, iam)

    assert iam_role == {
        'serviceAccounts': [{
            'email': _SA,
            'scopes': ['https://www.googleapis.com/auth/cloud-platform'],
        }]
    }
    assert not crm.mock_calls and not iam.mock_calls


def test_configured_account_on_tpu_vm_uses_tpu_shape():
    config = _provision_config(
        {
            'project_id': 'my-project',
            'vm_service_account': _SA,
        },
        node_config={'acceleratorType': 'v4-8'})

    iam_role = gcp_config._configure_iam_role(config, mock.MagicMock(),
                                              mock.MagicMock())

    assert iam_role == {
        'serviceAccount': {
            'email': _SA,
            'scope': ['https://www.googleapis.com/auth/cloud-platform'],
        }
    }


def test_unset_keeps_the_managed_skypilot_account(monkeypatch):
    managed = 'skypilot-v1@my-project.iam.gserviceaccount.com'
    looked_up = []

    def fake_get(email, project_id, iam):
        del project_id, iam
        looked_up.append(email)
        return {'email': email}

    monkeypatch.setattr(gcp_config, '_get_service_account', fake_get)
    monkeypatch.setattr(gcp_config, '_is_permission_satisfied',
                        lambda *args, **kwargs: (True, None))
    config = _provision_config({'project_id': 'my-project'})

    iam_role = gcp_config._configure_iam_role(config, mock.MagicMock(),
                                              mock.MagicMock())

    assert looked_up == [managed]
    assert iam_role['serviceAccounts'][0]['email'] == managed


def test_none_attaches_no_account_without_iam_calls():
    crm, iam = mock.MagicMock(), mock.MagicMock()
    config = _provision_config({
        'project_id': 'my-project',
        'vm_service_account': 'none',
    })

    iam_role = gcp_config._configure_iam_role(config, crm, iam)

    # An explicit empty list: GCE attaches no account, so the metadata server
    # has no token. Omitting the key would attach the default compute account.
    assert iam_role == {'serviceAccounts': []}
    assert not crm.mock_calls and not iam.mock_calls


def test_none_on_tpu_vm_is_refused():
    config = _provision_config(
        {
            'project_id': 'my-project',
            'vm_service_account': 'none',
        },
        node_config={'acceleratorType': 'v4-8'})

    with pytest.raises(ValueError, match='TPU'):
        gcp_config._configure_iam_role(config, mock.MagicMock(),
                                       mock.MagicMock())


@pytest.mark.parametrize('value', [
    _SA,
    '123456789-compute@developer.gserviceaccount.com',
    'none',
])
def test_schema_accepts_service_account_emails(value):
    common_utils.validate_schema({'gcp': {
        'vm_service_account': value
    }}, schemas.get_config_schema())


@pytest.mark.parametrize(
    'value', ['vm-runtime', 'someone@example.com', 'None', 'none@', 7])
def test_schema_rejects_non_service_account_values(value):
    with pytest.raises(Exception, match='vm_service_account'):
        common_utils.validate_schema({'gcp': {
            'vm_service_account': value
        }}, schemas.get_config_schema())


def _rendered_provider(monkeypatch, global_config):
    # pylint: disable=import-outside-toplevel
    from sky import resources
    from sky.backends import backend_utils
    from sky.clouds import Region
    from sky.clouds import Zone
    from sky.clouds.gcp import GCP
    from sky.utils import yaml_utils

    yaml_base, wheel_file = _setup_common_mocks(monkeypatch)
    del yaml_base
    config_dict = config_utils.Config.from_dict(global_config)
    monkeypatch.setattr(skypilot_config, '_get_loaded_config',
                        lambda *args, **kwargs: config_dict)
    rendered = {}
    monkeypatch.setattr(
        backend_utils.global_user_state, 'set_cluster_yaml',
        lambda cluster_name, yaml_str: rendered.update(yaml=yaml_str))
    to_provision = resources.Resources(cloud=GCP(),
                                       instance_type='c3-standard-8')
    backend_utils.write_cluster_config(to_provision=to_provision,
                                       num_nodes=1,
                                       cluster_config_template='gcp-ray.yml.j2',
                                       cluster_name='fake-gcp-vm-sa-cluster',
                                       local_wheel_path=wheel_file,
                                       wheel_hash='fake-wheel-hash',
                                       region=Region(name='us-west1'),
                                       zones=[Zone(name='us-west1-a')])
    return yaml_utils.safe_load(rendered['yaml'])['provider']


def test_template_omits_the_key_by_default(monkeypatch):
    provider = _rendered_provider(monkeypatch, {})
    assert 'vm_service_account' not in provider, provider


def test_template_renders_the_configured_account(monkeypatch):
    provider = _rendered_provider(monkeypatch,
                                  {'gcp': {
                                      'vm_service_account': _SA
                                  }})
    assert provider['vm_service_account'] == _SA


def test_template_renders_none_as_the_string_none(monkeypatch):
    # The provisioner compares against the string; a YAML null here would
    # silently fall back to skypilot-v1@.
    provider = _rendered_provider(monkeypatch,
                                  {'gcp': {
                                      'vm_service_account': 'none'
                                  }})
    assert provider['vm_service_account'] == 'none'
