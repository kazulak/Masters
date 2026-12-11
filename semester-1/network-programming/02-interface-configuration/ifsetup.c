/*
 * Copyright (C) 2020 Michal Kalewski <mkalewski at cs.put.poznan.pl>
 * Course-provided; modified in this repository: English messages and comments.
 *
 * Sets an interface's IPv4 address and netmask and brings it up:
 *   ifsetup IFNAME IP NETMASK
 * Needs CAP_NET_ADMIN.
 */

#include <arpa/inet.h>
#include <linux/if.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

/* Stores ADDRESS in the sockaddr_in that sa points to; returns -1 if it is invalid. */
static int set_inet(struct sockaddr *sa, const char *address)
{
  struct sockaddr_in *sin = (struct sockaddr_in *)sa;
  memset(sin, 0, sizeof *sin);
  sin->sin_family = AF_INET;
  return inet_pton(AF_INET, address, &sin->sin_addr) == 1 ? 0 : -1;
}

int main(int argc, char **argv)
{
  if (argc != 4) {
    fprintf(stderr, "usage: %s IFNAME IP NETMASK\n", argv[0]);
    fprintf(stderr, "example: %s eth0 192.168.1.100 255.255.255.0\n", argv[0]);
    return 2;
  }
  int sfd = socket(PF_INET, SOCK_DGRAM, 0);
  if (sfd < 0) {
    perror("socket");
    return EXIT_FAILURE;
  }

  struct ifreq ifr;
  memset(&ifr, 0, sizeof ifr);
  strncpy(ifr.ifr_name, argv[1], IFNAMSIZ - 1);

  if (set_inet(&ifr.ifr_addr, argv[2]) < 0) {
    fprintf(stderr, "invalid IP address: %s\n", argv[2]);
    return EXIT_FAILURE;
  }
  if (ioctl(sfd, SIOCSIFADDR, &ifr) < 0) {
    perror("SIOCSIFADDR");
    return EXIT_FAILURE;
  }

  if (set_inet(&ifr.ifr_netmask, argv[3]) < 0) {
    fprintf(stderr, "invalid netmask: %s\n", argv[3]);
    return EXIT_FAILURE;
  }
  if (ioctl(sfd, SIOCSIFNETMASK, &ifr) < 0) {
    perror("SIOCSIFNETMASK");
    return EXIT_FAILURE;
  }

  if (ioctl(sfd, SIOCGIFFLAGS, &ifr) < 0) {
    perror("SIOCGIFFLAGS");
    return EXIT_FAILURE;
  }
  ifr.ifr_flags |= IFF_UP | IFF_RUNNING;
  if (ioctl(sfd, SIOCSIFFLAGS, &ifr) < 0) {
    perror("SIOCSIFFLAGS");
    return EXIT_FAILURE;
  }

  printf("%s: address %s, netmask %s, up\n", argv[1], argv[2], argv[3]);
  close(sfd);
  return EXIT_SUCCESS;
}
