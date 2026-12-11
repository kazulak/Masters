/*
 * The request that remote_ifconfig_client sends and remote_ifconfig_server
 * applies, carried as the payload of an Ethernet frame of EtherType 0x8888.
 *
 * The struct goes over the wire as it is in memory, so both ends must have the
 * same byte order and layout (iri_type is a host int). Fine for a lab between
 * two Linux machines on the same architecture; a real protocol would define
 * every field's size and byte order.
 */
#ifndef IFRTINFO_H
#define IFRTINFO_H

#include <net/if.h>
#include <netinet/in.h>

#define ETH_P_CUSTOM 0x8888

enum { IRI_T_ADDRESS = 0, IRI_T_ROUTE = 1 };

struct ifrtinfo {
    int iri_type;                  /* IRI_T_ADDRESS or IRI_T_ROUTE */
    char iri_iname[IFNAMSIZ];      /* address: the interface to configure */
    struct sockaddr_in iri_iaddr;  /* address: the IP address */
    struct sockaddr_in iri_rtdst;  /* route: destination network */
    struct sockaddr_in iri_rtmsk;  /* route: its netmask */
    struct sockaddr_in iri_rtgip;  /* route: gateway */
};

#endif
